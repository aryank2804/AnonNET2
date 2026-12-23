#!/usr/bin/env python3
import argparse, csv, json, sys
from pathlib import Path
import numpy as np, cv2

FRAMES = [0, 20, 40, 60, 80]
BORDER = 100


def load_adaface(code_dir, weights, device):
    import torch
    sys.path.insert(0, code_dir)
    import net
    model = net.build_model("ir_101")
    sd = torch.load(weights, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("model.")})
    model.eval().to(device)

    def embed(bgr):
        x = torch.from_numpy(((bgr / 255.0) - 0.5) / 0.5).float().permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            f, _ = model(x)
        v = f[0].cpu().numpy()
        return v / np.linalg.norm(v)
    return embed


def load_magface(code_dir, weights, device, rgb):
    import torch
    sys.path.insert(0, code_dir)
    from models import iresnet
    model = iresnet.iresnet100(pretrained=False, num_classes=512)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)["state_dict"]
    own = model.state_dict()
    matched = {}
    for k, v in ckpt.items():
        parts = k.split(".")
        for cand in (".".join(parts[2:]), ".".join(parts[1:])):
            if cand in own and own[cand].shape == v.shape:
                matched[cand] = v
                break
    if len(matched) != len(own):
        sys.exit(f"MagFace checkpoint mismatch: loaded {len(matched)}/{len(own)} tensors")
    model.load_state_dict(matched)
    model.eval().to(device)

    def embed(bgr):
        img = bgr[:, :, ::-1] if rgb else bgr
        x = torch.from_numpy(np.ascontiguousarray(img) / 255.0).float().permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            v = model(x)[0].cpu().numpy()
        return v / np.linalg.norm(v)
    return embed


def read_frames(path, idx):
    cap = cv2.VideoCapture(str(path))
    out, i = {}, 0
    want = set(idx)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = fr
        i += 1
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", required=True)
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="adaface,magface_bgr,magface_rgb")
    ap.add_argument("--adaface-w"); ap.add_argument("--adaface-code")
    ap.add_argument("--magface-w"); ap.add_argument("--magface-code")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fallback", help="dir of ORIGINAL clips: if no face is found in an anonymized frame, use the face landmarks of the original frame")
    a = ap.parse_args()

    from insightface.app import FaceAnalysis
    from insightface.utils import face_align
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))

    fns = {}
    for m in a.models.split(","):
        if m == "adaface":
            fns[m] = load_adaface(a.adaface_code, a.adaface_w, a.device)
        elif m == "magface_bgr":
            fns[m] = load_magface(a.magface_code, a.magface_w, a.device, rgb=False)
        elif m == "magface_rgb":
            fns[m] = load_magface(a.magface_code, a.magface_w, a.device, rgb=True)
        else:
            sys.exit(f"unknown model {m} (ArcFace is deliberately not offered)")

    clips = [r["clip"] for r in csv.DictReader(open(a.sel))]
    if a.limit:
        clips = clips[:a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    for s in a.source:
        name, d = s.split("=", 1)
        d = Path(d)
        res = {m: {} for m in fns}
        n_missing = n_noface = n_fb = n_frames = 0
        for n, cid in enumerate(clips):
            if n % 100 == 0:
                print(f"[{name}] {n}/{len(clips)}", flush=True)
            p = d / f"{cid}.mp4"
            recs = {m: {"embeddings": [], "frame_indices": []} for m in fns}
            if not p.exists():
                n_missing += 1
            else:
                orig = None
                for fi, fr in sorted(read_frames(p, FRAMES).items()):
                    n_frames += 1
                    fr = cv2.copyMakeBorder(fr, BORDER, BORDER, BORDER, BORDER,
                                            cv2.BORDER_CONSTANT, value=(0, 0, 0))
                    faces = app.get(fr)
                    if not faces and a.fallback:
                        if orig is None:
                            orig = read_frames(Path(a.fallback) / f"{cid}.mp4", FRAMES)
                        if fi in orig:
                            of = cv2.copyMakeBorder(orig[fi], BORDER, BORDER, BORDER, BORDER,
                                                    cv2.BORDER_CONSTANT, value=(0, 0, 0))
                            faces = app.get(of)
                            n_fb += bool(faces)
                    if not faces:
                        continue
                    f = max(faces, key=lambda z: (z.bbox[2] - z.bbox[0]) * (z.bbox[3] - z.bbox[1]))
                    al = face_align.norm_crop(fr, f.kps, 112)
                    for m, fn in fns.items():
                        recs[m]["embeddings"].append(fn(al).tolist())
                        recs[m]["frame_indices"].append(fi)
                if not recs[next(iter(fns))]["embeddings"]:
                    n_noface += 1
            for m in fns:
                res[m][cid] = recs[m]
        for m in fns:
            (out / f"{m}_{name}.json").write_text(json.dumps(res[m]))
        print(f"[{name}] done: {len(clips)} clips, missing files {n_missing}, no face {n_noface}; frames {n_frames}, landmarks borrowed from original in {n_fb} -> {out}")


if __name__ == "__main__":
    main()
