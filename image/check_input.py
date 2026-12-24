#!/usr/bin/env python3
"""Input rules, checked before any model runs. Env: flux (InsightFace).
  1. the video can be read (MAX_FRAMES is the single-generation limit)
  2. no frame shows more than one face
Faces are found the way step 1 (gen_faces_sets.py) finds them: InsightFace buffalo_l detector, det_size 640,
default threshold, frame padded with a 100 px black border.
Usage: check_input.py OUT_JSON MAX_FRAMES REFUSED_DIR clip_id=/path/video ..."""
import json, sys
from itertools import chain
from pathlib import Path

import cv2
from insightface.app import FaceAnalysis
from runtime import configure_ort

configure_ort()

out_json, max_frames, refused_dir = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
items = [a.split("=", 1) for a in sys.argv[4:]]

app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))
print("input check: face finder running on", app.det_model.session.get_providers()[0], flush=True)

PAD = 100


def check_faces(clip, frames, fps, r, tail=()):
    h, w = frames[0].shape[:2]
    r.update(frames=len(frames), fps=fps, width=w, height=h)
    counts = []
    for i, f in enumerate(chain(frames, tail)):
        r["frames"] = max(r["frames"], i + 1)
        img = cv2.copyMakeBorder(f, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        faces = app.get(img)
        counts.append(len(faces))
        if len(faces) > 1:
            refused_dir.mkdir(parents=True, exist_ok=True)
            pic = refused_dir / f"{clip}_REFUSED_frame{i:03d}.jpg"
            for fa in faces:
                x1, y1, x2, y2 = (fa.bbox - PAD).astype(int)
                cv2.rectangle(f, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(f, f"{fa.det_score:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imwrite(str(pic), f)
            r["reason"] = (f"{len(faces)} faces in frame {i} (detector scores "
                           f"{', '.join(f'{fa.det_score:.2f}' for fa in faces)}); only one person per video. "
                           f"Picture of that frame: {pic.name}")
            return
    r["faces_per_frame"] = counts
    if not any(counts):
        r["reason"] = "no face found in any frame"
    else:
        r["ok"] = True
        r["frames_without_face"] = counts.count(0)


def remaining_frames(cap):
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame


result = {}
for clip, path in items:
    r = {"path": path, "ok": False}
    result[clip] = r
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while len(frames) <= max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    if not frames:
        r["reason"] = "could not read any frame (not a video, or a codec OpenCV cannot decode)"
    elif len(frames) > max_frames:
        check_faces(clip, frames, fps, r, remaining_frames(cap))
    else:
        check_faces(clip, frames, fps, r)
    cap.release()
    print(f"  {clip}: {'ok' if r['ok'] else 'REFUSED - ' + r['reason']}", flush=True)

Path(out_json).write_text(json.dumps(result, indent=1))
