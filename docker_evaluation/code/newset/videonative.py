#!/usr/bin/env python3
"""Does a method silently leave frames alone, and how stable is the face region over time?  No identity labels needed,
so it also works on AVA and HDTF. Uses only the original clip, the anonymised video and the face boxes that
ssim_outside.py already cached (it detects the boxes itself if they are missing).

Per frame, with the face box taken from the ORIGINAL (smoothed over 5 frames):
  face MAD   mean |anonymised - original| inside the face box (0-255 grey levels). A frame a method did not touch is
             near the codec-noise level (about 1-3); a swapped face is far above. 'untouched' = face MAD under T.
  ring MAD   same, in the band around the face up to the head box (hair, jaw, ears). Methods that only edit the inner face leave this at noise level.
  outer MAD  same, everywhere outside the head box (the floor: what an untouched region looks like after re-encoding).
  flicker    mean |second difference over time| of the face crop (48x48, grey, lightly blurred) of the anonymised video,
             divided by the same number for the ORIGINAL video. 1 = as steady as the real video; above 1 = flickers more.
Table 1: clips every method has. Table 2: how the untouched share moves with T (to see whether the 2 is a sensible cut).
Table 3: clips the method named by --ref (default ours) has NO video for (it refused): what the other methods did there.
  python videonative.py SET            SET: 256 mead side ava hdtf          Env a2, CPU is fine (GPU only helps the face detector).
Output: $R/anon2v3/videonative/summary.txt (+ clips.csv), R = the main R for the 256, $R/evalfake/SET for the others."""
import argparse, csv, json, os, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("set", choices=["256", "mead", "side", "ava", "hdtf", "pexels", "tiktok"])
ap.add_argument("--ref", default="ours")
ap.add_argument("--T", type=float, default=2.0, help="untouched = face MAD under this")
ap.add_argument("--run", type=int, default=5, help="a clip 'has a run' when this many frames in a row are untouched")
ap.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", "8")))
args = ap.parse_args()
R0 = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
R = R0 if args.set == "256" else R0 / "evalfake" / args.set
W = R / "anon2v3"
CACHE = W / "videonative"; CACHE.mkdir(parents=True, exist_ok=True)
BOXES = W / "ssim_outside" / "boxes"; BOXES.mkdir(parents=True, exist_ok=True)
FOLDERS = {"ours": W / "swaps", "anonnet": W / "anonnet_videos", "inswapper": W / "inswapper_256",
           "deepprivacy2": W / "deepprivacy2_256", "ciagan": W / "ciagan_256",
           "blur": W / "blur_256", "pixelation": W / "pixelation_256"}
HEAD = (0.45, 0.80, 0.30)                       # how far the head box reaches beyond the face box (left/right, above, below)
TS = [1, 2, 3, 4, 6]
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


_app = None
def boxes(c, frames):
    store = BOXES / f"{c}.json"
    if store.exists():
        return json.loads(store.read_text())
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis
        _app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        _app.prepare(ctx_id=0, det_size=(640, 640))
    found = []
    for f in frames:
        faces = _app.get(cv2.copyMakeBorder(f, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=(0, 0, 0)))
        b = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])).bbox - 100 if faces else None
        found.append(None if b is None else [float(v) for v in b])
    have = [i for i, b in enumerate(found) if b is not None]
    res = [found[i] if found[i] is not None else found[min(have, key=lambda j: abs(j - i))] for i in range(len(found))] if have else []
    store.write_text(json.dumps(res))
    return res


def smooth(bx, k=5):
    a = np.array(bx, np.float32)
    pad = np.pad(a, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([pad[i:i + len(a)] for i in range(k)]).mean(0)


def clamp(b, shape, grow=(0, 0, 0)):
    h, w = shape[:2]
    x1, y1, x2, y2 = b; bw, bh = x2 - x1, y2 - y1
    return (int(max(0, x1 - grow[0] * bw)), int(max(0, y1 - grow[1] * bh)), int(min(w, x2 + grow[0] * bw)), int(min(h, y2 + grow[2] * bh)))


def crops(frames, bx):
    out = []
    for f, b in zip(frames, bx):
        x1, y1, x2, y2 = clamp(b, f.shape)
        if x2 - x1 < 4 or y2 - y1 < 4:
            x1, y1, x2, y2 = 0, 0, f.shape[1], f.shape[0]
        g = cv2.cvtColor(f[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        out.append(cv2.GaussianBlur(cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32))
    return np.stack(out)


def d2(c):
    return float(np.abs(c[2:] - 2 * c[1:-1] + c[:-2]).mean()) if len(c) >= 3 else float("nan")


def work(job):
    c, todo = job
    orig = read(R / "veilv3/clips_81f" / f"{c}.mp4")
    bx = boxes(c, orig)
    if not bx or not orig:
        return c, {}
    bs = smooth(bx)
    co = crops(orig, bs); d2o = d2(co)
    res = {}
    for name, folder, stamp in todo:
        anon = read(folder / f"{c}.mp4")
        if len(anon) != len(orig) or anon[0].shape != orig[0].shape:
            res[name] = None; continue
        face, ring, outer = [], [], []
        for a, b, box in zip(orig, anon, bs):
            d = np.abs(a.astype(np.float32) - b.astype(np.float32)).mean(axis=2)
            fx1, fy1, fx2, fy2 = clamp(box, a.shape); hx1, hy1, hx2, hy2 = clamp(box, a.shape, HEAD)
            fa, ha, aa = max((fx2 - fx1) * (fy2 - fy1), 1), (hx2 - hx1) * (hy2 - hy1), d.size
            sf, sh, st = d[fy1:fy2, fx1:fx2].sum(), d[hy1:hy2, hx1:hx2].sum(), d.sum()
            face.append(sf / fa)
            ring.append((sh - sf) / max(ha - fa, 1))
            outer.append((st - sh) / max(aa - ha, 1))
        ca = crops(anon, bs)
        res[name] = {"stamp": stamp, "face": [round(float(v), 3) for v in face], "ring": float(np.mean(ring)), "outer": float(np.mean(outer)),
                     "flick": d2(ca) / max(d2o, 1e-6)}
    return c, res


if __name__ == "__main__":
    store = {n: CACHE / f"{n}.json" for n in FOLDERS}
    done = {n: (json.loads(p.read_text()) if p.exists() else {}) for n, p in store.items()}
    present = {}
    for n, folder in FOLDERS.items():
        present[n] = [c for c in clips if (folder / f"{c}.mp4").exists()]
        print(f"{n:13s} {len(present[n])} of {len(clips)} videos", flush=True)
    use = [n for n in FOLDERS if len(present[n]) >= MIN_SHARE * len(clips) or n == args.ref and present[n]]
    todo = {}
    for n in use:
        for c in present[n]:
            stamp = int((FOLDERS[n] / f"{c}.mp4").stat().st_mtime)
            if c not in done[n] or (done[n][c] or {}).get("stamp") != stamp:
                todo.setdefault(c, []).append((n, FOLDERS[n], stamp))
    print(f"{len(todo)} clips to do", flush=True)
    jobs = list(todo.items())
    if args.jobs > 1 and jobs:
        pool = Pool(args.jobs); it = pool.imap_unordered(work, jobs)
    else:
        it = map(work, jobs)
    for k, (c, res) in enumerate(it, 1):
        for n, v in res.items():
            done[n][c] = v
        if k % 20 == 0 or k == len(jobs):
            for n in use:
                tmp = store[n].with_suffix(".tmp"); tmp.write_text(json.dumps(done[n])); tmp.replace(store[n])
            print(f"  {k}/{len(jobs)}", flush=True)

    ok = lambda n, c: done[n].get(c) not in (None, {}) if c in done[n] else False
    for n in list(use):                      # a method whose videos cannot be compared (other size, no face) is left out, not allowed to empty the table
        if n != args.ref and sum(ok(n, c) for c in clips) < MIN_SHARE * len(clips):
            print(f"{n}: only {sum(ok(n, c) for c in clips)} of {len(clips)} videos could be compared (other size than the original?), left out", flush=True)
            use.remove(n)
    common = [c for c in clips if all(ok(n, c) for n in use)]
    ids = sorted({owner.get(c, c) for c in common})
    by = {i: [k for k, c in enumerate(common) if owner.get(c, c) == i] for i in ids}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([by[ids[i]] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(1000)] if common else []

    def untouched(rec, T):
        return float((np.array(rec["face"]) < T).mean())

    def longest(rec, T):
        best = cur = 0
        for v in rec["face"]:
            cur = cur + 1 if v < T else 0; best = max(best, cur)
        return best

    def cell(v, digits=1, pct=False):
        v = np.asarray(v, float) * (100 if pct else 1)
        lo, hi = np.percentile([v[d].mean() for d in draws], [2.5, 97.5])
        return f"{v.mean():.{digits}f} [{lo:.{digits}f},{hi:.{digits}f}]"

    L = [f"set {args.set}: {len(common)} clips that {', '.join(use)} all have, {len(ids)} people.   untouched = face MAD under {args.T}; 'run' = {args.run}+ untouched frames in a row.",
         "face/ring/outer MAD in grey levels (0-255): a frame left alone sits near the outer MAD floor. flicker: 1 = as steady as the original video, above 1 = flickers more.", ""]
    if common:
        L.append("TABLE 1  clips every method has")
        L.append(f"{'':13s}{'untouched frames %':24s}{'clips with a run %':24s}{'face MAD':22s}{'ring MAD':22s}{'outer MAD':22s}flicker")
        for n in use:
            r = [done[n][c] for c in common]
            L.append(f"{n:13s}{cell([untouched(x, args.T) for x in r], 1, True):24s}{cell([longest(x, args.T) >= args.run for x in r], 1, True):24s}"
                     f"{cell([np.mean(x['face']) for x in r]):22s}{cell([x['ring'] for x in r]):22s}{cell([x['outer'] for x in r]):22s}{cell([x['flick'] for x in r], 2)}")
        L += ["", "TABLE 2  untouched frames %, by cut-off T (the cut is sensible if the numbers hardly move between neighbouring T)",
              f"{'':13s}" + "".join(f"T={t:<8}" for t in TS)]
        for n in use:
            r = [done[n][c] for c in common]
            L.append(f"{n:13s}" + "".join(f"{100 * np.mean([untouched(x, t) for x in r]):<10.1f}" for t in TS))
    ref_missing = [c for c in clips if args.ref in use and c not in present[args.ref]]
    if ref_missing:
        L += ["", f"TABLE 3  the {len(ref_missing)} clips {args.ref} has no video for (it refused them): what the other methods did there (T={args.T})",
              f"{'':13s}{'clips':8s}{'untouched frames %':22s}{'clips with a run %':22s}{'worst clip: longest untouched run'}"]
        for n in use:
            if n == args.ref:
                continue
            r = [done[n][c] for c in ref_missing if ok(n, c)]
            if r:
                L.append(f"{n:13s}{len(r):<8d}{100 * np.mean([untouched(x, args.T) for x in r]):<22.1f}{100 * np.mean([longest(x, args.T) >= args.run for x in r]):<22.1f}{max(longest(x, args.T) for x in r)}")
    (CACHE / "summary.txt").write_text("\n".join(L) + "\n")
    with open(CACHE / "clips.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["clip", "method", "untouched", "longest_run", "face_mad", "ring_mad", "outer_mad", "flicker"])
        for n in use:
            for c in clips:
                if ok(n, c):
                    x = done[n][c]; w.writerow([c, n, round(untouched(x, args.T), 4), longest(x, args.T), round(float(np.mean(x["face"])), 3), round(x["ring"], 3), round(x["outer"], 3), round(x["flick"], 3)])
    print("\n" + "\n".join(L), flush=True)
    print(f"\nsaved: {CACHE / 'summary.txt'}")
