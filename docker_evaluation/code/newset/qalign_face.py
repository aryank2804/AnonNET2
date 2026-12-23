#!/usr/bin/env python3
"""Q-Align on the FACE CROP only (quality and aesthetics), so the background cannot decide the score.
Why: Q-Align on the whole frame mixes face and background, and our swap re-renders the whole frame. Here every video
(and the original) is cut to the same region first: the original's face box, grown by 25% on each side so hairline and chin
are included, 8 evenly spaced frames per video, exactly as qalign.py scores frames. Same model (q-future/one-align).
  python qalign_face.py SET        SET: 256 mead side ava hdtf         Env env_qalign, GPU (use run_qalign_face.sh)
Needs the face boxes that ssim_outside.py / videonative.py cached ($R/anon2v3/ssim_outside/boxes).
Output: $R/anon2v3/qalign_face/summary.txt  (R is $R/evalfake/SET for the sets)."""
import argparse, csv, json, os
from pathlib import Path
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("set", choices=["256", "mead", "side", "ava", "hdtf", "pexels", "tiktok"])
ap.add_argument("--frames", type=int, default=8)
ap.add_argument("--grow", type=float, default=0.25)
args = ap.parse_args()
R0 = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
R = R0 if args.set == "256" else R0 / "evalfake" / args.set
W = R / "anon2v3"; CACHE = W / "qalign_face"; CACHE.mkdir(parents=True, exist_ok=True)
BOXES = W / "ssim_outside" / "boxes"
FOLDERS = {"original": R / "veilv3/clips_81f", "ours": W / "swaps", "anonnet": W / "anonnet_videos", "inswapper": W / "inswapper_256",
           "deepprivacy2": W / "deepprivacy2_256", "ciagan": W / "ciagan_256", "blur": W / "blur_256", "pixelation": W / "pixelation_256"}
MIN_SHARE = float(os.environ.get("MIN_SHARE", "0.8"))
clips = (R / "veilv3/run256.txt").read_text().split()
owner = {r["clip"]: r["id"] for r in csv.DictReader(open(R / "veilv3/v3_selection.csv"))} if (R / "veilv3/v3_selection.csv").exists() else {}


def read(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)


def smooth(bx, k=5):
    a = np.array(bx, np.float32); pad = np.pad(a, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([pad[i:i + len(a)] for i in range(k)]).mean(0)


def load_scorer():
    if os.environ.get("QF_FAKE"):                     # stand-in, tests the arithmetic only
        return lambda imgs, task: float(np.mean([cv2.Laplacian(np.array(i), cv2.CV_32F).std() for i in imgs]))
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained("q-future/one-align", trust_remote_code=True, attn_implementation="eager",
                                                 torch_dtype=torch.float16, device_map={"": "cuda:0"}).eval()
    return lambda imgs, task: float(model.score(imgs, task_=task, input_="image").float().mean())


def main():
    from PIL import Image
    score = load_scorer()
    store = {n: CACHE / f"{n}.json" for n in FOLDERS}
    done = {n: (json.loads(p.read_text()) if p.exists() else {}) for n, p in store.items()}
    present = {n: [c for c in clips if (f / f"{c}.mp4").exists()] for n, f in FOLDERS.items()}
    use = [n for n in FOLDERS if n == "original" or len(present[n]) >= MIN_SHARE * len(clips)]
    for n in FOLDERS:
        print(f"{n:13s} {len(present[n])} of {len(clips)} videos{'' if n in use else '   (left out)'}", flush=True)
    missing = [c for c in clips if not (BOXES / f"{c}.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} clips have no cached face box in {BOXES} (run ssim_outside.py or videonative.py for this set first)")
    for n in use:
        todo = [c for c in present[n] if c not in done[n] or done[n][c]["stamp"] != int((FOLDERS[n] / f"{c}.mp4").stat().st_mtime)]
        for k, c in enumerate(todo, 1):
            fr = read(FOLDERS[n] / f"{c}.mp4"); bx = json.loads((BOXES / f"{c}.json").read_text())
            stamp = int((FOLDERS[n] / f"{c}.mp4").stat().st_mtime)
            if not fr or len(bx) != len(fr) and n == "original":
                done[n][c] = {"stamp": stamp, "quality": None, "aesthetics": None}; continue
            bx = smooth(bx[:len(fr)] if len(bx) >= len(fr) else bx + [bx[-1]] * (len(fr) - len(bx)))
            pick = []
            for i in np.linspace(0, len(fr) - 1, min(args.frames, len(fr))).astype(int):
                x1, y1, x2, y2 = bx[i]; bw, bh = x2 - x1, y2 - y1; h, w = fr[i].shape[:2]
                x1, y1, x2, y2 = int(max(0, x1 - args.grow * bw)), int(max(0, y1 - args.grow * bh)), int(min(w, x2 + args.grow * bw)), int(min(h, y2 + args.grow * bh))
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                pick.append(Image.fromarray(cv2.cvtColor(fr[i][y1:y2, x1:x2], cv2.COLOR_BGR2RGB)))
            done[n][c] = {"stamp": stamp, "quality": score(pick, "quality") if pick else None, "aesthetics": score(pick, "aesthetics") if pick else None}
            if k % 25 == 0 or k == len(todo):
                tmp = store[n].with_suffix(".tmp"); tmp.write_text(json.dumps(done[n])); tmp.replace(store[n]); print(f"  {n}: {k}/{len(todo)}", flush=True)
        tmp = store[n].with_suffix(".tmp"); tmp.write_text(json.dumps(done[n])); tmp.replace(store[n])
    ok = lambda n, c: c in done[n] and done[n][c]["quality"] is not None
    common = [c for c in clips if all(ok(n, c) for n in use)]
    ids = sorted({owner.get(c, c) for c in common}); by = {i: [k for k, c in enumerate(common) if owner.get(c, c) == i] for i in ids}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([by[ids[i]] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(1000)]
    def cell(v, d=2):
        v = np.asarray(v); lo, hi = np.percentile([v[x].mean() for x in draws], [2.5, 97.5]); return f"{v.mean():.{d}f} [{lo:.{d}f},{hi:.{d}f}]"
    X = {n: {k: np.array([done[n][c][k] for c in common]) for k in ("quality", "aesthetics")} for n in use}
    L = [f"set {args.set}: {len(common)} clips every method has, {len(ids)} people. Q-Align on the face crop only (original's face box +{int(args.grow * 100)}%), higher = better.", "",
         f"{'':13s}{'quality':24s}{'aesthetics':24s}"]
    for n in use:
        L.append(f"{n:13s}{cell(X[n]['quality']):24s}{cell(X[n]['aesthetics']):24s}")
    L += ["", "ours minus X (positive = ours higher):"]
    for n in use:
        if n not in ("ours", "original"):
            L.append(f"  vs {n:13s}{cell(X['ours']['quality'] - X[n]['quality']):24s}{cell(X['ours']['aesthetics'] - X[n]['aesthetics']):24s}")
    (CACHE / "summary.txt").write_text("\n".join(L) + "\n"); print("\n" + "\n".join(L) + f"\nsaved: {CACHE / 'summary.txt'}")


if __name__ == "__main__":
    main()
