#!/usr/bin/env python3
"""Crops for the clips our swap refused because the face was too small for its face tracker (MediaPipe).
For each refused clip of SET: InsightFace finds the face on every 2nd frame (on the ORIGINAL clip); the crop is one fixed box
for all frames, with the shape of the frame, centred on the face's mean position, 4 face-widths wide (wider if the face moves),
kept inside the frame. The swap then runs on that crop and pastes it back with a soft edge (swap.py's --crop code).
  python crops.py SET          SET: 256 mead side ava hdtf pexels tiktok      Env a2. CPU is fine.
Output: $R/anon2v3/sets/SET/crops.csv (clip,left,top,right,bottom as fractions, face width / crop width) and todo_crop.txt"""
import csv, os, sys
from pathlib import Path
import cv2
import numpy as np

R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
W = R / "anon2v3"
DIRS = {"256": "veilv3/clips_81f", "mead": "veilmead/clips_81f", "side": "veilside/clips_81f", "ava": "veilwild/clips_v2",
        "hdtf": "veilhdtf/clips_81f", "pexels": "veilpexels/clips_81f", "tiktok": "veiltiktok/clips_81f"}
S = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in DIRS else sys.exit(__doc__)
WIDTHS = float(os.environ.get("CROP_WIDTHS", "4"))
lst = W / "sets" / S / "list.txt" if S != "256" else R / "veilv3/run256.txt"
out_dir = W / ("swaps" if S == "256" else f"swaps_{S}")
todo = [c for c in lst.read_text().split() if not (out_dir / f"{c}.mp4").exists()]
print(f"{S}: {len(todo)} clips without our video")

if os.environ.get("TT_FAKE"):
    def faces(img):
        g = (img.min(2) > 235).astype(np.uint8)
        _, _, st, _ = cv2.connectedComponentsWithStats(g)
        return [np.array([s[0], s[1], s[0] + s[2], s[1] + s[3]], float) for s in st[1:] if s[4] > 50]
else:
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.3)
    def faces(img):
        return [f.bbox for f in sorted(app.get(img), key=lambda f: -f.det_score)]

rows, skipped = [], []
for c in todo:
    cap = cv2.VideoCapture(str(R / DIRS[S] / f"{c}.mp4"))
    boxes, i, w, h = [], 0, 0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        if i % 2 == 0:
            fs = faces(f)
            if fs:
                prev = boxes[-1] if boxes else None
                b = min(fs, key=lambda b: np.hypot(*((b[:2] + b[2:]) / 2 - (prev[:2] + prev[2:]) / 2))) if prev is not None else fs[0]
                boxes.append(np.asarray(b, float))
        i += 1
    cap.release()
    if len(boxes) < 5:
        skipped.append(c); continue
    B = np.stack(boxes)
    fw, fh = np.median(B[:, 2] - B[:, 0]), np.median(B[:, 3] - B[:, 1])
    cx, cy = (B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2
    cw = max(WIDTHS * fw, np.ptp(cx) + 3 * fw)
    ch = cw * h / w
    need_h = np.ptp(cy) + 4 * fh
    if ch < need_h:
        ch = need_h; cw = ch * w / h
    cw, ch = min(cw, w), min(ch, h)
    x0 = float(np.clip(np.mean(cx) - cw / 2, 0, w - cw)); y0 = float(np.clip(np.mean(cy) - ch / 2, 0, h - ch))
    rows.append([c, round(x0 / w, 4), round(y0 / h, 4), round((x0 + cw) / w, 4), round((y0 + ch) / h, 4), round(fw / cw, 3), round(fw / w, 3)])

with open(W / "sets" / S / "crops.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["clip", "left", "top", "right", "bottom", "face_frac_in_crop", "face_frac_in_frame"]); wr.writerows(rows)
(W / "sets" / S / "todo_crop.txt").write_text("".join(r[0] + "\n" for r in rows))
if rows:
    print(f"crops for {len(rows)} clips: face width / crop width median {np.median([r[5] for r in rows]):.2f} "
          f"(was {np.median([r[6] for r in rows]):.2f} of the whole frame)")
if skipped:
    print(f"no crop (InsightFace found the face in fewer than 5 frames): {len(skipped)} {' '.join(skipped)}")
print(f"saved {W / 'sets' / S / 'crops.csv'} and todo_crop.txt")
