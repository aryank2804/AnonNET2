#!/usr/bin/env python3
"""Face-only quality: how good the face itself is, with the background out of the picture (Q-Align scores the whole frame,
and our swap re-renders the whole frame). Uses the quality signal the two recognisers already carry:
  AdaFace feature norm   (AdaFace's own image-quality measure: low for blurry or degraded faces)
  MagFace magnitude      (MagFace's quality measure, trained so a clear, well-posed face has a larger magnitude)
Same detector, 100 px border, alignment and original-landmark fallback as embed_all.py; 8 evenly spaced frames per clip.
Higher = better quality face. 'original' is the reference. 95% ranges resample people.
  python face_quality.py SET        SET: 256 mead side ava hdtf     Env a2, GPU.    Output: $R/anon2v3/face_quality/summary.txt
These are recogniser quality scores, not human realism: read them next to Q-Align and the user study."""
import argparse, csv, json, os, sys
from pathlib import Path
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("set", choices=["256", "mead", "side", "ava", "hdtf", "pexels", "tiktok"])
ap.add_argument("--frames", type=int, default=8)
args = ap.parse_args()
R0 = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
R = R0 if args.set == "256" else R0 / "evalfake" / args.set
W = R / "anon2v3"; CACHE = W / "face_quality"; CACHE.mkdir(parents=True, exist_ok=True)
FOLDERS = {"original": R / "veilv3/clips_81f", "ours": W / "swaps", "anonnet": W / "anonnet_videos", "inswapper": W / "inswapper_256",
           "deepprivacy2": W / "deepprivacy2_256", "ciagan": W / "ciagan_256", "blur": W / "blur_256", "pixelation": W / "pixelation_256"}
ADA_W, ADA_CODE = R0 / "weights/adaface_ir101_ms1mv3.ckpt", os.path.expanduser("~/AdaFace")
MAG_W, MAG_CODE = R0 / "weights/magface_iresnet100.pth", os.path.expanduser("~/MagFace")
BORDER, MIN_SHARE = 100, float(os.environ.get("MIN_SHARE", "0.8"))
clips = (R / "veilv3/run256.txt").read_text().split()
owner = {r["clip"]: r["id"] for r in csv.DictReader(open(R / "veilv3/v3_selection.csv"))} if (R / "veilv3/v3_selection.csv").exists() else {}


def read(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def load():
    """detector, adaface(bgr112)->norm, magface(bgr112)->magnitude, aligner"""
    if os.environ.get("FQ_FAKE"):                    # stand-ins, for testing the arithmetic only
        class F:
            def __init__(s, k): s.kps = k; s.bbox = np.array([0, 0, 10, 10])
        app = type("A", (), {"get": lambda self, im: [F(np.zeros((5, 2)))]})()
        return app, lambda a: float(cv2.Laplacian(a, cv2.CV_32F).std()), lambda a: float(a.std()), lambda im, k: cv2.resize(im[:112, :112], (112, 112))
    import torch
    from insightface.app import FaceAnalysis
    from insightface.utils import face_align
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    sys.path.insert(0, ADA_CODE); import net
    ada = net.build_model("ir_101")
    sd = torch.load(ADA_W, map_location="cpu", weights_only=False)["state_dict"]
    ada.load_state_dict({k[6:]: v for k, v in sd.items() if k.startswith("model.")}); ada.eval().cuda()
    sys.path.insert(0, MAG_CODE); from models import iresnet
    mag = iresnet.iresnet100(pretrained=False, num_classes=512)
    ck = torch.load(MAG_W, map_location="cpu", weights_only=False)["state_dict"]; own = mag.state_dict(); matched = {}
    for k, v in ck.items():
        parts = k.split(".")
        for cand in (".".join(parts[2:]), ".".join(parts[1:])):
            if cand in own and own[cand].shape == v.shape:
                matched[cand] = v; break
    if len(matched) != len(own):
        sys.exit(f"MagFace checkpoint mismatch: loaded {len(matched)}/{len(own)} tensors")
    mag.load_state_dict(matched); mag.eval().cuda()
    def f_ada(bgr):
        x = torch.from_numpy(((bgr / 255.0) - 0.5) / 0.5).float().permute(2, 0, 1)[None].cuda()
        with torch.no_grad():
            _, nrm = ada(x)
        return float(nrm.reshape(-1)[0])
    def f_mag(bgr):
        x = torch.from_numpy(np.ascontiguousarray(bgr) / 255.0).float().permute(2, 0, 1)[None].cuda()
        with torch.no_grad():
            v = mag(x)[0].cpu().numpy()
        return float(np.linalg.norm(v))
    return app, f_ada, f_mag, face_align.norm_crop and (lambda im, k: face_align.norm_crop(im, k, 112))


def main():
    app, f_ada, f_mag, align = load()
    border = lambda f: cv2.copyMakeBorder(f, BORDER, BORDER, BORDER, BORDER, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    store = {n: CACHE / f"{n}.json" for n in FOLDERS}
    done = {n: (json.loads(p.read_text()) if p.exists() else {}) for n, p in store.items()}
    present = {n: [c for c in clips if (f / f"{c}.mp4").exists()] for n, f in FOLDERS.items()}
    use = [n for n in FOLDERS if n == "original" or len(present[n]) >= MIN_SHARE * len(clips)]
    for n in FOLDERS:
        print(f"{n:13s} {len(present[n])} of {len(clips)} videos{'' if n in use else '   (left out)'}", flush=True)
    for n in use:
        todo = [c for c in present[n] if c not in done[n] or done[n][c]["stamp"] != int((FOLDERS[n] / f"{c}.mp4").stat().st_mtime)]
        for k, c in enumerate(todo, 1):
            fr = read(FOLDERS[n] / f"{c}.mp4")
            if not fr:
                continue
            orig = read(FOLDERS["original"] / f"{c}.mp4") if n != "original" else fr
            A, M, found = [], [], 0
            for i in np.linspace(0, len(fr) - 1, min(args.frames, len(fr))).astype(int):
                im = border(fr[i]); faces = app.get(im); own_face = bool(faces)
                if not faces and i < len(orig):
                    faces = app.get(border(orig[i]))
                if not faces:
                    continue
                f = max(faces, key=lambda z: (z.bbox[2] - z.bbox[0]) * (z.bbox[3] - z.bbox[1]))
                al = align(im, f.kps); A.append(f_ada(al)); M.append(f_mag(al)); found += own_face
            done[n][c] = {"stamp": int((FOLDERS[n] / f"{c}.mp4").stat().st_mtime), "ada": float(np.mean(A)) if A else None,
                          "mag": float(np.mean(M)) if M else None, "own": found, "n": len(A)}
            if k % 25 == 0 or k == len(todo):
                tmp = store[n].with_suffix(".tmp"); tmp.write_text(json.dumps(done[n])); tmp.replace(store[n]); print(f"  {n}: {k}/{len(todo)}", flush=True)
        tmp = store[n].with_suffix(".tmp"); tmp.write_text(json.dumps(done[n])); tmp.replace(store[n])
    ok = lambda n, c: c in done[n] and done[n][c]["ada"] is not None
    common = [c for c in clips if all(ok(n, c) for n in use)]
    ids = sorted({owner.get(c, c) for c in common}); by = {i: [k for k, c in enumerate(common) if owner.get(c, c) == i] for i in ids}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([by[ids[i]] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(1000)]
    def cell(v, d=2):
        v = np.asarray(v); lo, hi = np.percentile([v[x].mean() for x in draws], [2.5, 97.5]); return f"{v.mean():.{d}f} [{lo:.{d}f},{hi:.{d}f}]"
    X = {n: {k: np.array([done[n][c][k] for c in common]) for k in ("ada", "mag")} for n in use}
    L = [f"set {args.set}: {len(common)} clips every method has, {len(ids)} people. Higher = better face quality (recogniser quality scores).", "",
         f"{'':13s}{'AdaFace norm':24s}{'MagFace magnitude':24s}"]
    for n in use:
        L.append(f"{n:13s}{cell(X[n]['ada']):24s}{cell(X[n]['mag']):24s}")
    L += ["", "ours minus X (positive = ours higher):"]
    for n in use:
        if n not in ("ours", "original"):
            L.append(f"  vs {n:13s}{cell(X['ours']['ada'] - X[n]['ada']):24s}{cell(X['ours']['mag'] - X[n]['mag']):24s}")
    (CACHE / "summary.txt").write_text("\n".join(L) + "\n"); print("\n" + "\n".join(L) + f"\nsaved: {CACHE / 'summary.txt'}")


if __name__ == "__main__":
    main()
