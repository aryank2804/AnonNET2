#!/usr/bin/env python3
"""AdaFace + MagFace embeddings of EVERY frame, for every method. Env: a2.
Same detector, alignment, 100 px border and original-landmark fallback as v3_embed.py.
These feed the T1 / T2 / T3a attacks and the identity-consistency test."""
import os, sys
import common as C

OUT = C.T / "raw/embed"
ADA_W, ADA_CODE = C.R / "weights/adaface_ir101_ms1mv3.ckpt", os.path.expanduser("~/AdaFace")
MAG_W, MAG_CODE = C.R / "weights/magface_iresnet100.pth", os.path.expanduser("~/MagFace")
BORDER = 100


def main():
    import cv2
    import numpy as np
    from insightface.app import FaceAnalysis
    from insightface.utils import face_align
    sys.path.insert(0, str(C.V))
    from v3_embed import load_adaface, load_magface

    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    ada = load_adaface(ADA_CODE, ADA_W, "cuda")
    mag = load_magface(MAG_CODE, MAG_W, "cuda", rgb=False)

    def border(f):
        return cv2.copyMakeBorder(f, BORDER, BORDER, BORDER, BORDER, cv2.BORDER_CONSTANT, value=(0, 0, 0))

    def one(key):
        method, clip = key.split("/")
        frames, _ = C.read_video(C.METHODS[method] / f"{clip}.mp4")
        orig = None
        idx, A, M, borrowed = [], [], [], 0
        for i, fr in enumerate(frames):
            fr = border(fr)
            faces = app.get(fr)
            if not faces and method != "original":
                if orig is None:
                    orig, _ = C.read_video(C.ORIG / f"{clip}.mp4")
                if i < len(orig):
                    faces = app.get(border(orig[i]))
                    borrowed += bool(faces)
            if not faces:
                continue
            f = max(faces, key=lambda z: (z.bbox[2] - z.bbox[0]) * (z.bbox[3] - z.bbox[1]))
            al = face_align.norm_crop(fr, f.kps, 112)
            idx.append(i)
            A.append(ada(al))
            M.append(mag(al))
        C.write_atomic(OUT / method / f"{clip}.npz", lambda t: np.savez(
            t, idx=np.array(idx), adaface=np.array(A, np.float32).reshape(-1, 512),
            magface=np.array(M, np.float32).reshape(-1, 512), n_frames=len(frames), borrowed=borrowed))

    keys = [f"{m}/{c}" for m in C.methods_present() for c in C.available(m)]
    for m in C.methods_present():
        (C.T / "queue/embed/locks" / m).mkdir(parents=True, exist_ok=True)
        (C.T / "queue/embed/failed" / m).mkdir(parents=True, exist_ok=True)

    def done(k):
        m, c = k.split("/")
        out, src = OUT / m / f"{c}.npz", C.METHODS[m] / f"{c}.mp4"
        return out.exists() and out.stat().st_mtime >= src.stat().st_mtime      # a redone video is redone here too

    C.work(keys, done, one, C.T / "queue/embed", "embed")


if __name__ == "__main__":
    main()
