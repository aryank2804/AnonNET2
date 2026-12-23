#!/usr/bin/env python3
"""The OFFICIAL VBench functions for subject consistency (DINO), background consistency (CLIP) and motion
smoothness (AMT-S), one video at a time, plus the DINO inter-frame distance used for Delta-GT.
Env: vbench, with VBench's source and a few extra packages on PYTHONPATH (go.sh does that)."""
import common as C

OUT = C.T / "raw/vbench"
CODE = C.T / "code/VBench"


def main():
    import clip as openai_clip
    import torch
    import torch.nn.functional as F
    from vbench.utils import load_video, dino_transform
    from vbench.subject_consistency import subject_consistency
    from vbench.background_consistency import background_consistency
    from vbench.motion_smoothness import MotionSmoothness

    dino = torch.hub.load("facebookresearch/dino:main", "dino_vitb16").cuda().eval()
    cmodel, preprocess = openai_clip.load("ViT-B/32", device="cuda")
    motion = MotionSmoothness(str(CODE / "vbench/third_party/amt/cfgs/AMT-S.yaml"),
                              str(C.WEIGHTS / "amt-s.pth"), "cuda")

    def one(key):
        method, clip = key.split("/")
        path = str(C.METHODS[method] / f"{clip}.mp4")
        with torch.no_grad():
            subj = subject_consistency(dino, [path], "cuda", False)[0]
            back = background_consistency(cmodel, preprocess, [path], "cuda", False)[0]
            smooth = float(motion.motion_score(path))
            x = dino_transform(224)(load_video(path)).cuda()
            f = F.normalize(dino(x), dim=-1)
            step = float((1 - (f[1:] * f[:-1]).sum(-1)).mean())
        C.write_json(OUT / method / f"{clip}.json", {
            "subject_consistency": float(subj), "background_consistency": float(back),
            "motion_smoothness": smooth, "dino_step": step})

    keys = [f"{m}/{c}" for m in C.methods_present() for c in C.available(m)]
    for m in C.methods_present():
        (C.T / "queue/vbench/locks" / m).mkdir(parents=True, exist_ok=True)
        (C.T / "queue/vbench/failed" / m).mkdir(parents=True, exist_ok=True)

    def done(k):
        m, c = k.split("/")
        out, src = OUT / m / f"{c}.json", C.METHODS[m] / f"{c}.mp4"
        return out.exists() and out.stat().st_mtime >= src.stat().st_mtime

    C.work(keys, done, one, C.T / "queue/vbench", "vbench")


if __name__ == "__main__":
    main()
