#!/usr/bin/env python3
"""Does the swapped video keep what the original does? Head pose, mouth, eyes and gaze, frame by frame. CPU only.
Env: bench.  Usage: quality_check.py [list.txt] [videos_dir]   (defaults: $R/anon2v3/pilot40.txt, $R/anon2v3/swaps)"""
import csv, os, sys
from pathlib import Path
import cv2, numpy as np

R = Path(os.environ["R"]); W = R / "anon2v3"
LIST = Path(sys.argv[1] if len(sys.argv) > 1 else W / "pilot40.txt")
VIDS = Path(sys.argv[2] if len(sys.argv) > 2 else W / "swaps")
SIXD = Path(os.environ.get("SIXD", R / "veilbench/6DRepNet_300W_LP_AFLW2000.pth"))
PAD = 100

import mediapipe as mp
mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True,
                                       min_detection_confidence=0.5)
pose_model = None
if SIXD.exists():
    import torch, torchvision.transforms as T
    from PIL import Image
    from sixdrepnet import SixDRepNet
    from sixdrepnet.utils import compute_euler_angles_from_rotation_matrices as to_euler
    pose_model = SixDRepNet(gpu_id=-1, dict_path=str(SIXD)).model.eval()
    prep = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(),
                      T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
else:
    print("head pose SKIPPED, weights not found:", SIXD)

def frames(path, size=None):
    """All frames with a black border. If size (w, h) is given, frames of another size are resized to it."""
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        if size and (f.shape[1], f.shape[0]) != size:
            f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
            resized.add(path.stem)
        out.append(cv2.copyMakeBorder(f, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=(0, 0, 0)))

resized, uneven = set(), []

def landmarks(img):
    r = mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks:
        return None
    h, w = img.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in r.multi_face_landmarks[0].landmark])

def signals(p):
    d = lambda i, j: np.linalg.norm(p[i] - p[j])
    def look(iris, a, b):                       # where the iris sits between the eye corners (0..1)
        v = p[b] - p[a]
        return float(np.dot(p[iris] - p[a], v) / (np.dot(v, v) + 1e-8))
    return {"mouth": d(13, 14) / (d(33, 263) + 1e-8),
            "eyes": (d(159, 145) / (d(33, 133) + 1e-8) + d(386, 374) / (d(362, 263) + 1e-8)) / 2,
            "gaze": (look(468, 33, 133) + look(473, 362, 263)) / 2}

def pose(img, p):
    (x1, y1), (x2, y2) = p.min(0), p.max(0)
    mx, my = 0.25 * (x2 - x1), 0.25 * (y2 - y1)
    crop = img[max(0, int(y1 - my)):int(y2 + my), max(0, int(x1 - mx)):int(x2 + mx)]
    with torch.no_grad():
        e = to_euler(pose_model(prep(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))).unsqueeze(0)))
    e = e[0].numpy() * 180 / np.pi
    return np.array([e[1], e[0], e[2]])         # yaw, pitch, roll

def face_mask(shape, p):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(p.astype(np.int32)), 1)
    return m

def ssim_map(a, b):
    a, b = a.astype(np.float32), b.astype(np.float32)
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    ma, mb = g(a), g(b)
    va, vb, cov = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    return ((2 * ma * mb + 6.5025) * (2 * cov + 58.5225)) / ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225))

def picture(f, g, p, q):
    """Background similarity (outside both faces, border excluded), and face sharpness in each video."""
    mp_, mq = face_mask(f.shape, p), face_mask(g.shape, q)
    size = int(0.15 * np.ptp(p[:, 0])) | 1
    bg = cv2.dilate(mp_ | mq, np.ones((size, size), np.uint8)) == 0
    bg[:PAD + 6] = bg[-PAD - 6:] = bg[:, :PAD + 6] = bg[:, -PAD - 6:] = False
    a, b = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    mse = np.mean((f[bg].astype(np.float32) - g[bg]) ** 2) if bg.any() else np.nan
    sharp = lambda gray, m: float(cv2.Laplacian(gray, cv2.CV_32F)[cv2.erode(m, np.ones((5, 5), np.uint8)) > 0].var())
    return {"ssim": float(ssim_map(a, b)[bg].mean()) if bg.any() else np.nan,
            "psnr": float(10 * np.log10(255 ** 2 / max(mse, 1e-6))), "sharp_a": sharp(a, mp_), "sharp_b": sharp(b, mq)}

def flicker(prev, cur, m):
    return float(np.abs(cur.astype(np.float32) - prev)[m > 0].mean())

def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 1e-6 and np.std(b) > 1e-6 else np.nan

clips = [c for c in LIST.read_text().split() if (VIDS / f"{c}.mp4").exists()]
print(f"videos from {VIDS.name}: {len(clips)} of {len(LIST.read_text().split())}", flush=True)
rows = []
for n, clip in enumerate(clips, 1):
    src = frames(R / "veilv3/clips_81f" / f"{clip}.mp4")
    out = frames(VIDS / f"{clip}.mp4", (src[0].shape[1] - 2 * PAD, src[0].shape[0] - 2 * PAD))
    if len(out) != len(src):
        uneven.append(f"{clip} {len(out)}/{len(src)}")
    a, b, errs, pics, fa, fb, in_src, in_both = [], [], [], [], [], [], 0, 0
    for i, (f, g) in enumerate(zip(src, out)):
        p = landmarks(f)
        if p is None:
            continue
        in_src += 1
        q = landmarks(g)
        if q is None:
            continue
        in_both += 1
        a.append(signals(p)); b.append(signals(q))
        pics.append(picture(f, g, p, q))
        if i:
            m = face_mask(f.shape, p)
            fa.append(flicker(src[i - 1], f, m)); fb.append(flicker(out[i - 1], g, m))
        if pose_model is not None and i % 4 == 0:
            diff = np.abs(pose(f, p) - pose(g, q))
            errs.append(np.minimum(diff, 360 - diff))
    if not a:
        print(f"[{n}/{len(clips)}] {clip}: no face found", flush=True)
        continue
    s = lambda d, k: np.array([x[k] for x in d])
    yaw, pitch, roll = np.mean(errs, axis=0) if errs else (np.nan,) * 3
    rows.append({"clip": clip, "yaw_err": yaw, "pitch_err": pitch, "roll_err": roll,
                 "mouth_follow": corr(s(a, "mouth"), s(b, "mouth")), "mouth_diff": np.mean(np.abs(s(a, "mouth") - s(b, "mouth"))),
                 "eye_follow": corr(s(a, "eyes"), s(b, "eyes")), "gaze_diff": np.mean(np.abs(s(a, "gaze") - s(b, "gaze"))),
                 "face_kept": in_both / in_src,
                 "bg_ssim": np.nanmean([x["ssim"] for x in pics]), "bg_psnr": np.nanmean([x["psnr"] for x in pics]),
                 "sharpness_ratio": np.mean([x["sharp_b"] for x in pics]) / (np.mean([x["sharp_a"] for x in pics]) + 1e-8),
                 "flicker_ratio": np.mean(fb) / (np.mean(fa) + 1e-8) if fa else np.nan})
    print(f"[{n}/{len(clips)}] {clip}: yaw err {yaw:.1f}, mouth follow {rows[-1]['mouth_follow']:.2f}", flush=True)

if not rows:
    sys.exit("nothing to report")
(W / "quality").mkdir(exist_ok=True)
with open(W / "quality" / f"{LIST.stem}_{VIDS.name}.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

def mean(k):
    v = np.array([r[k] for r in rows], float)
    return np.nanmean(v) if np.isfinite(v).any() else np.nan

print(f"\n=== {VIDS.name}: average over {len(rows)} clips ===")
print(f"clips with another frame size: {len(resized)}, with another frame count: {len(uneven)} {uneven[:3]}")
print(f"head pose error (degrees):  yaw {mean('yaw_err'):.1f}  pitch {mean('pitch_err'):.1f}  roll {mean('roll_err'):.1f}")
print(f"mouth follows original:     {mean('mouth_follow'):.2f}   (1 = same movement, 0 = unrelated)")
print(f"eyes follow original:       {mean('eye_follow'):.2f}")
print(f"mouth opening difference:   {mean('mouth_diff'):.3f}   (0 = same)")
print(f"gaze difference:            {mean('gaze_diff'):.3f}   (0 = same)")
print(f"frames with face kept:      {100 * mean('face_kept'):.1f}%")
print(f"background similarity:      SSIM {mean('bg_ssim'):.3f}  PSNR {mean('bg_psnr'):.1f} dB   (SSIM 1 = identical)")
print(f"face sharpness vs original: {mean('sharpness_ratio'):.2f}x   (1 = same, above 1 = sharper than the original)")
print(f"face flicker vs original:   {mean('flicker_ratio'):.2f}x   (1 = same, above 1 = more change between frames)")
print("\nweakest mouth movement (watch these):")
for r in sorted((r for r in rows if np.isfinite(r["mouth_follow"])), key=lambda r: r["mouth_follow"])[:5]:
    print(f"  {r['mouth_follow']:.2f}  {r['clip']}")
