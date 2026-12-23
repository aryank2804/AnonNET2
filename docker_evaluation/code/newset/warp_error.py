#!/usr/bin/env python3
"""Motion-compensated temporal warping error in the face box: the standard way to measure flicker in video-to-video work
(Lai et al., ECCV 2018), without VBench. For every pair of consecutive frames the motion is taken from the ORIGINAL video
(Farneback optical flow), the previous frame of each video is warped with it, and the difference to the next frame is measured
inside the original's face box, leaving out pixels where the flow is unreliable (forward-backward check). A steady video
that moves the way the original does scores low; flicker, texture crawling and jitter score high.
  warp       mean |warped previous - next| in grey levels (frames at 320 px wide)
  vs orig    warp divided by the same number for the ORIGINAL video (1 = as steady as the real video)
  sharpness  the face's gradient strength relative to the original. A sharper video can score a little higher for that reason alone,
             so read the two columns together. (A "texture-corrected" error was tried and dropped: noise raises gradients and hid the flicker.)
  python warp_error.py SET        SET: 256 mead side ava hdtf    Env a2, CPU.   Output: $R/anon2v3/warp/summary.txt  (+ clips.csv)
R is the main R for the 256 and $R/evalfake/SET for the others, like ssim_outside.py."""
import argparse, csv, json, os
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("set", choices=["256", "mead", "side", "ava", "hdtf", "pexels", "tiktok"])
ap.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", "8")))
args = ap.parse_args()
R0 = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
R = R0 if args.set == "256" else R0 / "evalfake" / args.set
W = R / "anon2v3"; CACHE = W / "warp"; CACHE.mkdir(parents=True, exist_ok=True)
BOXES = W / "ssim_outside" / "boxes"
FOLDERS = {"ours": W / "swaps", "anonnet": W / "anonnet_videos", "inswapper": W / "inswapper_256", "deepprivacy2": W / "deepprivacy2_256",
           "ciagan": W / "ciagan_256", "blur": W / "blur_256", "pixelation": W / "pixelation_256"}
MIN_SHARE = float(os.environ.get("MIN_SHARE", "0.8")); WID = 320
clips = (R / "veilv3/run256.txt").read_text().split()
owner = {r["clip"]: r["id"] for r in csv.DictReader(open(R / "veilv3/v3_selection.csv"))} if (R / "veilv3/v3_selection.csv").exists() else {}


def read_small(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        s = WID / f.shape[1]
        out.append(cv2.cvtColor(cv2.resize(f, (WID, int(f.shape[0] * s)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32))


def flow(a, b):
    return cv2.calcOpticalFlowFarneback(a.astype(np.uint8), b.astype(np.uint8), None, 0.5, 3, 15, 3, 5, 1.2, 0)


def warp(img, fl, grid):
    return cv2.remap(img, grid[0] + fl[..., 0], grid[1] + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def grad(img):
    gx, gy = cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1)
    return np.sqrt(gx * gx + gy * gy)


def work(job):
    c, todo, scale_w = job
    orig = read_small(R / "veilv3/clips_81f" / f"{c}.mp4")
    bp = BOXES / f"{c}.json"
    if len(orig) < 3 or not bp.exists():
        return c, {}
    bx = np.array(json.loads(bp.read_text()), np.float32)
    if len(bx) != len(orig) or not len(bx):
        return c, {}
    sc = orig[0].shape[1] / scale_w
    h, w = orig[0].shape
    k = 5; pad = np.pad(bx, ((k // 2, k // 2), (0, 0)), mode="edge"); bx = np.stack([pad[i:i + len(bx)] for i in range(k)]).mean(0) * sc
    grid = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fls, masks = [], []
    for t in range(len(orig) - 1):
        f, b = flow(orig[t], orig[t + 1]), flow(orig[t + 1], orig[t])
        back = warp(b, f, grid)
        ok = (np.linalg.norm(f + back, axis=2) < 1.0).astype(np.float32)          # forward-backward consistent pixels
        x1, y1, x2, y2 = [int(v) for v in bx[t + 1]]
        m = np.zeros((h, w), np.float32); m[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)] = 1
        fls.append(f); masks.append(ok * m)
    def score(frames):
        e, g = [], []
        for t in range(len(frames) - 1):
            m = masks[t]
            if m.sum() < 50:
                continue
            e.append(float((np.abs(warp(frames[t], fls[t], grid) - frames[t + 1]) * m).sum() / m.sum()))
            g.append(float((grad(frames[t + 1]) * m).sum() / m.sum()))
        return (float(np.mean(e)), float(np.mean(g))) if e else None
    res = {"original": score(orig)}
    for name, folder, stamp in todo:
        v = read_small(folder / f"{c}.mp4")
        res[name] = (score(v) if len(v) == len(orig) else None, stamp)
    return c, res


if __name__ == "__main__":
    store = {n: CACHE / f"{n}.json" for n in list(FOLDERS) + ["original"]}
    done = {n: (json.loads(p.read_text()) if p.exists() else {}) for n, p in store.items()}
    present = {n: [c for c in clips if (f / f"{c}.mp4").exists()] for n, f in FOLDERS.items()}
    for n in FOLDERS:
        print(f"{n:13s} {len(present[n])} of {len(clips)} videos", flush=True)
    use = [n for n in FOLDERS if len(present[n]) >= MIN_SHARE * len(clips)]
    todo = {}
    for n in use:
        for c in present[n]:
            stamp = int((FOLDERS[n] / f"{c}.mp4").stat().st_mtime)
            if c not in done[n] or done[n][c].get("stamp") != stamp:
                todo.setdefault(c, []).append((n, FOLDERS[n], stamp))
    jobs = []
    for c, t in todo.items():
        cap = cv2.VideoCapture(str(R / "veilv3/clips_81f" / f"{c}.mp4")); fw = cap.get(cv2.CAP_PROP_FRAME_WIDTH); cap.release()
        jobs.append((c, t, fw))
    print(f"{len(jobs)} clips to do", flush=True)
    it = Pool(args.jobs).imap_unordered(work, jobs) if args.jobs > 1 and jobs else map(work, jobs)
    for k, (c, res) in enumerate(it, 1):
        for n, v in res.items():
            if n == "original":
                done["original"][c] = {"v": v, "stamp": 0}
            else:
                done[n][c] = {"v": v[0], "stamp": v[1]}
        if k % 20 == 0 or k == len(jobs):
            for n in done:
                tmp = store[n].with_suffix(".tmp"); tmp.write_text(json.dumps(done[n])); tmp.replace(store[n])
            print(f"  {k}/{len(jobs)}", flush=True)
    got = lambda n, c: c in done[n] and done[n][c].get("v")
    for n in list(use):
        if sum(bool(got(n, c)) for c in clips) < MIN_SHARE * len(clips):
            print(f"{n}: only {sum(bool(got(n, c)) for c in clips)} of {len(clips)} videos could be compared (other size than the original?), left out", flush=True)
            use.remove(n)
    common = [c for c in clips if got("original", c) and all(got(n, c) for n in use)]
    ids = sorted({owner.get(c, c) for c in common}); by = {i: [k for k, c in enumerate(common) if owner.get(c, c) == i] for i in ids}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([by[ids[i]] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(1000)] if common else []
    def cell(v, d=3):
        v = np.asarray(v); lo, hi = np.percentile([v[x].mean() for x in draws], [2.5, 97.5]); return f"{v.mean():.{d}f} [{lo:.{d}f},{hi:.{d}f}]"
    E = {n: np.array([done[n][c]["v"][0] for c in common]) for n in ["original"] + use}
    Gn = {n: np.array([done[n][c]["v"][1] for c in common]) for n in ["original"] + use}
    L = [f"set {args.set}: {len(common)} clips every method has, {len(ids)} people.  Lower = steadier.  ratio 1 = as steady as the original video.", "",
         f"{'':13s}{'warp error':24s}{'ratio to original':24s}{'face sharpness vs original':26s}"]
    for n in ["original"] + use:
        L.append(f"{n:13s}{cell(E[n], 2):24s}{cell(E[n] / E['original'], 2):24s}{cell(Gn[n] / Gn['original'], 2):26s}")
    L += ["", "ours minus X on the ratio to the original (negative = ours steadier):"]
    for n in use:
        if n != "ours":
            L.append(f"  vs {n:13s}" + cell((E["ours"] - E[n]) / E["original"], 3))
    (CACHE / "summary.txt").write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L) + f"\nsaved: {CACHE / 'summary.txt'}")
