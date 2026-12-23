#!/usr/bin/env python3
"""Head pose error (SixDRepNet) and expression error (MediaPipe face-mesh landmarks), frame by frame against
the original. Env: bench.
The old script took "the first 68 MediaPipe points" as mouth and brows; in MediaPipe's numbering they are not.
Here the lips, eyes and eyebrows are MediaPipe's own named point sets."""
import os, sys
import common as C

OUT = C.T / "raw/posexpr"
SIXD = C.R / "veilbench/6DRepNet_300W_LP_AFLW2000.pth"


def main():
    import cv2
    import numpy as np
    import torch
    import torchvision.transforms as TT
    from PIL import Image
    import mediapipe as mp
    from insightface.app import FaceAnalysis
    from sixdrepnet import SixDRepNet
    from sixdrepnet.utils import compute_euler_angles_from_rotation_matrices

    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    net = SixDRepNet(gpu_id=0, dict_path=str(SIXD)).model.cuda().eval()
    tf = TT.Compose([TT.Resize(224), TT.CenterCrop(224), TT.ToTensor(),
                     TT.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    fm = mp.solutions.face_mesh
    mesh = fm.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False,
                       min_detection_confidence=0.5)
    keep = sorted({i for s in (fm.FACEMESH_LIPS, fm.FACEMESH_LEFT_EYE, fm.FACEMESH_RIGHT_EYE,
                               fm.FACEMESH_LEFT_EYEBROW, fm.FACEMESH_RIGHT_EYEBROW) for e in s for i in e})

    def border(f):
        return cv2.copyMakeBorder(f, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    def box(f):
        faces = app.get(f)
        if not faces:
            return None
        b = max(faces, key=lambda z: (z.bbox[2] - z.bbox[0]) * (z.bbox[3] - z.bbox[1])).bbox
        w, h = b[2] - b[0], b[3] - b[1]
        H, W = f.shape[:2]
        return (max(int(b[0] - .25 * w), 0), max(int(b[1] - .25 * h), 0),
                min(int(b[2] + .25 * w), W), min(int(b[3] + .25 * h), H))

    def pose(crops):
        x = torch.stack([tf(Image.fromarray(c[:, :, ::-1].copy())) for c in crops]).cuda()
        with torch.no_grad():
            e = compute_euler_angles_from_rotation_matrices(net(x)) * 180 / np.pi
        e = e.cpu().numpy()
        return np.stack([e[:, 1], e[:, 0], e[:, 2]], 1)          # yaw, pitch, roll

    def expr(f):
        r = mesh.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if not r.multi_face_landmarks:
            return None
        p = np.array([[l.x * f.shape[1], l.y * f.shape[0], l.z * f.shape[1]]
                      for l in r.multi_face_landmarks[0].landmark[:468]])
        p = (p - p.mean(0)) / (np.linalg.norm(np.ptp(p, axis=0)[:2]) + 1e-8)
        return p[keep].ravel()

    cache = {}

    def original(clip):
        if clip not in cache:
            frames = [border(f) for f in C.read_video(C.ORIG / f"{clip}.mp4")[0]]
            boxes = [box(f) for f in frames]
            have = [i for i, b in enumerate(boxes) if b is not None]
            if not have:
                raise RuntimeError("no face in the original clip")
            boxes = [b if b is not None else boxes[min(have, key=lambda j: abs(j - i))] for i, b in enumerate(boxes)]
            P = pose([f[b[1]:b[3], b[0]:b[2]] for f, b in zip(frames, boxes)])
            E = [expr(f) for f in frames]
            cache.clear()
            cache[clip] = (boxes, P, E)
        return cache[clip]

    def one(key):
        clip, method = key.split("/")
        boxes, P0, E0 = original(clip)
        frames = [border(f) for f in C.read_video(C.METHODS[method] / f"{clip}.mp4")[0]]
        n = min(len(frames), len(boxes))
        crops, ee = [], []
        for i in range(n):
            f = frames[i]
            b = box(f) or boxes[i]                      # no face found: look where the original face was
            crops.append(f[b[1]:b[3], b[0]:b[2]] if b[2] > b[0] and b[3] > b[1] else f)
            e = expr(f)
            if e is not None and E0[i] is not None:
                ee.append(float(np.linalg.norm(e - E0[i])))
        err = np.abs((pose(crops) - P0[:n] + 180) % 360 - 180)
        C.write_json(OUT / method / f"{clip}.json", {
            "yaw_err": float(err[:, 0].mean()), "pitch_err": float(err[:, 1].mean()),
            "roll_err": float(err[:, 2].mean()), "expr_err": float(np.mean(ee)) if ee else None,
            "expr_frames": len(ee), "frames": n, "orig_abs_yaw": float(np.median(np.abs(P0[:, 0])))})

    methods = [m for m in C.methods_present() if m != "original"]
    keys = [f"{c}/{m}" for c in C.clips() for m in methods if (C.METHODS[m] / f"{c}.mp4").exists()]
    for c in C.clips():
        (C.T / "queue/posexpr/locks" / c).mkdir(parents=True, exist_ok=True)
        (C.T / "queue/posexpr/failed" / c).mkdir(parents=True, exist_ok=True)

    def done(k):
        c, m = k.split("/")
        out, src = OUT / m / f"{c}.json", C.METHODS[m] / f"{c}.mp4"
        return out.exists() and out.stat().st_mtime >= src.stat().st_mtime

    C.work(keys, done, one, C.T / "queue/posexpr", "posexpr")


if __name__ == "__main__":
    main()
