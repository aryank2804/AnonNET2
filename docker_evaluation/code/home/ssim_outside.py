#!/usr/bin/env python3
"""How much of the picture outside the face is changed: SSIM and PSNR with the face masked out.
One mask per frame, taken from the ORIGINAL, so every method is judged on exactly the same pixels.
Two masks: 'face' (face box) and 'head' (much larger box, so hair changes do not count).
Env: a2. CPU is fine (GPU faster for the first pass). Resumable."""
import csv, json, os
from pathlib import Path
import cv2, numpy as np

R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
W = R / "anon2v3"
CACHE = W / "ssim_outside"; (CACHE / "boxes").mkdir(parents=True, exist_ok=True)
FOLDERS = {"ours": W / "swaps", "AnonNET": W / "anonnet_videos", "inswapper": W / "inswapper_256",
           "DeepPrivacy2": W / "deepprivacy2_256", "ablation A": W / "ablA_256",
           "blur": W / "blur_256", "pixelation": W / "pixelation_256"}
# how far each mask reaches beyond the face box, as a share of the box: left/right, above, below
MASKS = {"face": (0.05, 0.10, 0.05), "head": (0.45, 0.80, 0.30)}

clips = (R / "veilv3/run256.txt").read_text().split()
owner = {r["clip"]: r["id"] for r in csv.DictReader(open(R / "veilv3/v3_selection.csv"))}

def read(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)

app = None
def boxes(c, frames):
    """Largest face box in every original frame; a frame with none gets the nearest frame's box."""
    store = CACHE / "boxes" / f"{c}.json"
    if store.exists():
        return json.loads(store.read_text())
    global app
    if app is None:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                           providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
    found = []
    for f in frames:
        faces = app.get(cv2.copyMakeBorder(f, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=(0, 0, 0)))
        b = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1])).bbox - 100 if faces else None
        found.append(None if b is None else [float(v) for v in b])
    have = [i for i, b in enumerate(found) if b is not None]
    res = [found[i] if found[i] is not None else found[min(have, key=lambda j: abs(j - i))]
           for i in range(len(found))] if have else []
    store.write_text(json.dumps(res))
    return res

def outside(shape, box, grow):
    side, up, down = grow
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    m = np.zeros(shape, np.uint8)
    cv2.rectangle(m, (int(x1 - side * w), int(y1 - up * h)), (int(x2 + side * w), int(y2 + down * h)), 255, -1)
    return cv2.dilate(m, np.ones((11, 11), np.uint8)) == 0     # the SSIM window must not reach into the face

def ssim_map(a, b):
    a, b = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (a, b)]
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))

def score(orig, anon, bx):
    out = {k: {"ssim": [], "psnr": [], "share": []} for k in MASKS}
    for a, b, box in zip(orig, anon, bx):
        s = ssim_map(a, b)
        err = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(axis=2)
        for k, grow in MASKS.items():
            keep = outside(a.shape[:2], box, grow)
            out[k]["share"].append(keep.mean())
            if keep.sum() < 200:          # hardly any picture left beside the face: nothing to judge
                continue
            out[k]["ssim"].append(s[keep].mean())
            out[k]["psnr"].append(10 * np.log10(255 ** 2 / max(err[keep].mean(), 1.0)))
    return {k: {n: float(np.mean(v)) if v else None for n, v in d.items()} for k, d in out.items()}

res, todo = {}, {}
for name, folder in FOLDERS.items():
    have = [c for c in clips if (folder / f"{c}.mp4").exists()]
    if len(have) < float(__import__("os").environ.get("MIN_SHARE", "0.9")) * len(clips):
        print(f"{name}: {len(have)} of {len(clips)} videos, left out" + (" (rerun when it is finished)" if have else ""))
        continue
    store = CACHE / f"{name.replace(' ', '_')}.json"
    done = json.loads(store.read_text()) if store.exists() else {}
    res[name] = done
    for c in have:
        stamp = int((folder / f"{c}.mp4").stat().st_mtime)
        if c not in done or done[c]["stamp"] != stamp:
            todo.setdefault(c, []).append((name, folder, store, stamp))

print(f"{len(todo)} clips to do", flush=True)
def save():
    for name, done in res.items():
        store = CACHE / f"{name.replace(' ', '_')}.json"
        tmp = store.with_suffix(".tmp"); tmp.write_text(json.dumps(done)); tmp.replace(store)

skipped = []
for n, (c, jobs) in enumerate(todo.items(), 1):
    orig = read(R / "veilv3/clips_81f" / f"{c}.mp4")
    bx = boxes(c, orig)
    for name, folder, _, stamp in jobs:
        anon = read(folder / f"{c}.mp4")
        ok = bx and len(anon) == len(orig) and anon[0].shape == orig[0].shape
        if ok:
            res[name][c] = {"stamp": stamp, **score(orig, anon, bx)}
        else:
            res[name].pop(c, None); skipped.append(f"{name}:{c}")
    if n % 20 == 0 or n == len(todo):
        save(); print(f"  {n}/{len(todo)}", flush=True)
save()
if skipped:
    print(f"skipped (other size or frame count, or no face in the original): {len(skipped)}", " ".join(skipped[:10]))

_ms = float(__import__("os").environ.get("MIN_SHARE", "0.9"))
for _n in [n for n in res if n != "ours" and sum(1 for c in clips if c in res[n]) < _ms * len(clips)]:
    print(f"{_n}: only {sum(1 for c in clips if c in res[_n])} of {len(clips)} clips comparable (other frame size or count), left out of the table")
    del res[_n]
common = sorted(set.intersection(*(set(res[n]) & set(clips) for n in res)))
common = [c for c in common if all(res[n][c][k]["ssim"] is not None for n in res for k in MASKS)]
ids = sorted({owner[c] for c in common})
by_id = {i: [k for k, c in enumerate(common) if owner[c] == i] for i in ids}
rng = np.random.default_rng(0)
draws = [np.concatenate([by_id[ids[i]] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(1000)]

def cell(v, digits):
    v = np.asarray(v)
    lo, hi = np.percentile([v[d].mean() for d in draws], [2.5, 97.5])
    return f"{v.mean():.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"

lines = [f"{len(common)} clips that every method has, {len(ids)} people. Higher = less changed. SSIM 1 = identical."]
for k in MASKS:
    share = np.mean([res[next(iter(res))][c][k]["share"] for c in common])
    lines.append(f"\n{k} masked out ({share:.0%} of the picture is compared)")
    lines.append(f"{'':16s}{'SSIM':28s}PSNR (dB)")
    for name, d in res.items():
        lines.append(f"{name:16s}{cell([d[c][k]['ssim'] for c in common], 3):28s}{cell([d[c][k]['psnr'] for c in common], 1)}")
(CACHE / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
