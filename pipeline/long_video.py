"""Sequential DreamID-V inference. See README for the overlap algorithm's provenance."""
from itertools import islice
import json
import math
import os
from pathlib import Path
import shutil
import sys

MAX_FRAMES = 81
OVERLAP = 8
STRIDE = MAX_FRAMES - OVERLAP


def checked_lengths():
    path = os.environ.get("ANONNET2_CHECK")
    if not path:
        return {}
    return {key: item["frames"] for key, item in json.loads(Path(path).read_text()).items()
            if item["ok"]}


def decoded(cap):
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame


def is_long(path, expected):
    if expected is not None:
        return expected > MAX_FRAMES
    # Standalone swap scripts can run without the container's input check.
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        return all(cap.grab() for _ in range(MAX_FRAMES + 1))
    finally:
        cap.release()


def windows(source):
    """Yield (original frames, generated prefix to discard), with no redundant last call."""
    source = iter(source)
    frames = list(islice(source, MAX_FRAMES))
    if frames:
        yield frames, 0
    while fresh := list(islice(source, STRIDE)):
        frames = frames[-OVERLAP:] + fresh
        yield frames, OVERLAP


def padded_length(n):
    return n + (1 - n) % 4


def infer_window(model, root, d, frames, fps, args, write, read):
    import generate_dreamidv as gd
    import numpy as np
    import cv2

    sys.path.insert(0, str(root / "dvx"))
    sys.path.insert(0, str(root / "anon2v3"))
    try:
        import tolerant_v2
    finally:
        del sys.path[:2]
    gd.get_video_npy = tolerant_v2.get_video_npy
    temp = d / "temp_generated"
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir()
    video_in, ref = d / "input.mp4", d / "ref.png"
    pose, mask = temp / "input_pose.mp4", temp / "input_mask.mp4"
    write(video_in, frames, fps)
    gd.generate_pose_and_mask_videos(str(video_in), str(ref))
    if not pose.exists() or not mask.exists():
        raise RuntimeError("pose or mask video was not written")
    if args.pose_only:
        overlay = []
        for f, p, m in zip(read(video_in), read(pose), read(mask), strict=True):
            f[p.max(axis=2) > 60] = (0, 255, 0)
            f[cv2.Canny((m[:, :, 0] > 127).astype(np.uint8) * 255, 50, 150) > 0] = (0, 0, 255)
            overlay.append(f)
        return model, overlay

    import dreamidv_wan
    from dreamidv_wan.configs import WAN_CONFIGS, SIZE_CONFIGS
    if model is None:
        model = dreamidv_wan.DreamIDV(config=WAN_CONFIGS["swapface"],
                                     checkpoint_dir=str(root / "models/wan2.1-1.3B"),
                                     dreamidv_ckpt=str(root / "dvx/weights/dreamidv.pth"),
                                     device_id=0, rank=0)
    video = model.generate("chang face", [str(video_in), str(mask), str(ref), str(pose)],
                           size=SIZE_CONFIGS["832*480"], frame_num=len(frames), shift=5.0,
                           sample_solver="unipc", sampling_steps=args.steps, guide_scale_img=args.guide,
                           seed=args.seed, offload_model=True)
    rgb = ((video.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()
    return model, rgb[:, :, :, ::-1]


def swap_long(model, root, clip, path, face, final, crop, args, write, read, expected):
    import cv2
    import numpy as np

    d = root / "anon2v3/work" / args.out_name / clip
    d.mkdir(parents=True, exist_ok=True)
    (d / "long_video").touch()
    shutil.copy(face, d / "ref.png")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if not args.pose_only:
        import torch
        torch.cuda.reset_peak_memory_stats()

    def output_frames():
        nonlocal model
        count = 0
        for src, drop in windows(decoded(cap)):
            if not drop:
                h, w = src[0].shape[:2]
                l, t, r, b = map(float, crop.split(",")) if crop else (0, 0, 1, 1)
                x, y = int(w * l), int(h * t)
                cw, ch = int(w * r) - x, int(h * b) - y
                scale = math.sqrt(832 * 480 / (cw * ch))
                size = int(cw * scale) // 16 * 16, int(ch * scale) // 16 * 16
                alpha = np.ones((ch, cw), np.float32)
                if crop:
                    feather = max(2, int(min(cw, ch) * 0.08))
                    alpha[:] = 0
                    alpha[feather:-feather, feather:-feather] = 1
                    alpha = cv2.GaussianBlur(alpha, (0, 0), feather / 2)
                alpha = alpha[..., None]

            n = len(src)
            print(f"{clip}: frames [{count-drop}, {count+n-drop}), discard {drop}", flush=True)
            frames = [cv2.resize(f[y:y+ch, x:x+cw], size, interpolation=cv2.INTER_LANCZOS4) for f in src]
            frames += [frames[-1]] * (padded_length(n) - n)
            model, result = infer_window(model, root, d, frames, fps, args, write, read)
            if len(result) != len(frames):
                raise RuntimeError(f"expected {len(frames)} generated frames, got {len(result)}")
            for i in range(drop, n):
                if args.pose_only:
                    yield result[i]
                else:
                    gen = cv2.resize(result[i], (cw, ch), interpolation=cv2.INTER_AREA)
                    out = src[i].copy()
                    region = out[y:y+ch, x:x+cw]
                    region[:] = (alpha * gen + (1 - alpha) * region).astype(np.uint8)
                    yield out
                count += 1
            del result, frames
        if not count or (expected is not None and count != expected):
            raise RuntimeError(f"expected {expected} frames, assembled {count}")

    try:
        write(d / "overlay.mp4" if args.pose_only else final, output_frames(), fps)
    finally:
        cap.release()
    if not args.pose_only:
        peak = torch.cuda.max_memory_allocated() / 1e9
        final.with_suffix(".peak").write_text(f"{peak:.1f}")
    return model
