#!/usr/bin/env python3
"""Second try for clips the swap refused (face too small for MediaPipe): one fixed crop around the face.
The box is computed exactly as in the cluster's ~/crop/crops.py (copied here as pipeline/crops_reference.py);
only the loop over a whole set is replaced by a list of clips given on the command line. Env: flux. CPU is fine.
  crop_one.py OUT_CSV clip_id=/path/video ...
Writes OUT_CSV with the columns swap_crops.py reads (clip,left,top,right,bottom as fractions)."""
import csv, os, sys
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from runtime import configure_ort

configure_ort()

WIDTHS = float(os.environ.get("CROP_WIDTHS", "4"))
out_csv = sys.argv[1]
todo = [a.split("=", 1) for a in sys.argv[2:]]

app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.3)
def faces(img):
    return [f.bbox for f in sorted(app.get(img), key=lambda f: -f.det_score)]

def crop_box(boxes, w, h):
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
    return [round(x0 / w, 4), round(y0 / h, 4), round((x0 + cw) / w, 4), round((y0 + ch) / h, 4),
            round(fw / cw, 3), round(fw / w, 3)]


rows, skipped = [], []
for c, path in todo:
    # ---- from here to the end of the loop: same lines as crops.py ----
    cap = cv2.VideoCapture(path)
    boxes, i, w, h = [], 0, 0, 0
    windows = Path(out_csv).parent / "anon2v3/work/out" / c / "windows"
    local_boxes = {}
    if windows.exists():
        for window in windows.iterdir():
            if not (window / "result_hr.mp4").exists():
                start = int(window.name)
                local_boxes[start] = []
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
                for start, local in local_boxes.items():
                    if start <= i < start + 81:
                        local.append(boxes[-1])
        i += 1
    cap.release()
    if len(boxes) < 5:
        skipped.append(c); continue
    rows.append([c, *crop_box(boxes, w, h)])
    for start, local in local_boxes.items():
        if len(local) >= 5:
            crop = crop_box(local, w, h)
            (windows / f"{start:08d}" / "retry_crop.txt").write_text(",".join(map(str, crop[:4])))

with open(out_csv, "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["clip", "left", "top", "right", "bottom", "face_frac_in_crop", "face_frac_in_frame"]); wr.writerows(rows)
for r in rows:
    print(f"  {r[0]}: crop {r[1:5]} (face is {r[6]:.0%} of the frame width, {r[5]:.0%} of the crop)", flush=True)
for c in skipped:
    print(f"  {c}: no crop (InsightFace found the face in fewer than 5 of the frames it looked at)", flush=True)
