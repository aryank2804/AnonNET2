#!/usr/bin/env python3
"""DreamID-V (standard model + MediaPipe pose, upscaled input) on VEIL-Bench clips with AnonNET2's FLUX faces.
Reads clips and faces, writes only under akhurana/dvx."""
import argparse, csv, json, math, os, shutil, sys, time, traceback
from pathlib import Path
from long_video import checked_lengths, is_long, swap_long

ap = argparse.ArgumentParser()
ap.add_argument("clips", nargs="+", help="clip ids, or a .txt file with one id per line")
ap.add_argument("--retarget", choices=["neutral", "off"], default="neutral")
ap.add_argument("--crop", help="left,top,right,bottom as fractions, e.g. 0.26,0.08,1,0.9 (other people in shot)")
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--guide", type=float, default=4.0)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out-name", default="out")
ap.add_argument("--pose-only", action="store_true", help="only write the pose overlay, no generation")
a = ap.parse_args()

R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
X, V = R / "dvx", R / "veilbench"
REPO = X / "DreamID-V"
OUT = R / "anon2v3" / a.out_name
OUT.mkdir(parents=True, exist_ok=True)
os.environ["DREAMIDV_RETARGET"] = a.retarget
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(REPO)); sys.path.append(str(REPO / "pose"))
os.chdir(REPO)

import cv2, imageio, numpy as np

def read(p):
    cap, out = cv2.VideoCapture(str(p)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(f)

def write(p, frames, fps):
    tmp = p.with_name(p.stem + ".part.mp4")
    w = imageio.get_writer(str(tmp), fps=fps, codec="libx264", quality=None, macro_block_size=1,
                           ffmpeg_params=["-crf", "12"])
    try:
        for f in frames:
            w.append_data(f[:, :, ::-1])
    finally:
        w.close()
    tmp.replace(p)

def current_anonnet2(clip, n):
    """Existing AnonNET2 output, shifted to line up with the 81-frame original."""
    d = V / "anonymized/dreamidv_pad100/anonymized"
    path = next((p for p in (d / f"{clip}.mp4", d / f"{clip}__scene_000.mp4") if p.exists()), None)
    if path is None:
        return None
    frames = read(path)
    start = 0
    man = V / "anonymized/dreamidv/workdirs" / clip / "scene_manifest.json"
    if man.exists():
        ids = [i for i in json.loads(man.read_text())["identities"] if i["id"] == 0]
        if ids:
            start = ids[0]["scenes"][0]["start_frame"]
    return [frames[min(max(i - start, 0), len(frames) - 1)] for i in range(n)]

clips = []
for c in a.clips:
    clips += [l.strip() for l in open(c) if l.strip()] if c.endswith(".txt") else [c]

lengths = checked_lengths()
model, failed = None, []
for k, clip in enumerate(clips, 1):
    final = OUT / f"{clip}.mp4"
    if final.exists() and not a.pose_only:
        print(f"[{k}/{len(clips)}] done already: {clip}")
        continue
    try:
        print(f"\n[{k}/{len(clips)}] {clip}", flush=True)
        src_path = R / __import__("os").environ.get("CLIPS", "veilv3/clips_81f") / f"{clip}.mp4"
        face = R / __import__("os").environ.get("WORK", "anon2v3") / "faces" / f"{clip}.png"
        assert src_path.exists(), f"no clip: {src_path}"
        assert face.exists(), f"no generated face: {face}"
        with open(os.environ["CROPS_CSV"]) as crop_file:
            _cr = {row["clip"]: ",".join(row[key] for key in ("left", "top", "right", "bottom"))
                   for row in csv.DictReader(crop_file)}
        _c = _cr.get(clip, a.crop)
        expected = lengths.get(clip)
        if is_long(src_path, expected):
            model = swap_long(model, R, clip, src_path, face, final, _c, a, write, read, expected, retry=True)
            continue
        src = read(src_path)
        fps = cv2.VideoCapture(str(src_path)).get(cv2.CAP_PROP_FPS) or 25
        N, (h, w) = len(src), src[0].shape[:2]

        l, t, r, b = map(float, _c.split(",")) if _c else (0, 0, 1, 1)
        print("crop:", _c, flush=True)
        x0, y0 = int(w * l), int(h * t)
        cw, ch = int(w * r) - x0, int(h * b) - y0
        scale = math.sqrt(832 * 480 / (cw * ch))                 # upscale small clips
        W, H = int(cw * scale) // 16 * 16, int(ch * scale) // 16 * 16

        d = R / "anon2v3/work" / a.out_name / clip
        shutil.rmtree(d, ignore_errors=True)                     # never reuse stale pose files
        (d / "temp_generated").mkdir(parents=True)
        frames = [cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_LANCZOS4) for f in src]
        frames += [frames[-1]] * ((N + 2) // 4 * 4 + 1 - N)      # model needs 4n+1 frames
        write(d / "input.mp4", frames, fps)
        shutil.copy(face, d / "ref.png")
        print(f"source {w}x{h}, {N} frames -> model {W}x{H}, {len(frames)} frames", flush=True)

        from generate_dreamidv import generate_pose_and_mask_videos
        import generate_dreamidv as _gd; sys.path.insert(0, str(X)); sys.path.insert(0, str(R / 'anon2v3')); import tolerant_v2; _gd.get_video_npy = tolerant_v2.get_video_npy
        generate_pose_and_mask_videos(str(d / "input.mp4"), str(d / "ref.png"))
        pose, mask = d / "temp_generated/input_pose.mp4", d / "temp_generated/input_mask.mp4"
        assert pose.exists() and mask.exists(), "pose or mask video was not written"
        overlay = []
        for f, p, m in zip(read(d / "input.mp4"), read(pose), read(mask)):
            f[p.max(axis=2) > 60] = (0, 255, 0)
            f[cv2.Canny((m[:, :, 0] > 127).astype(np.uint8) * 255, 50, 150) > 0] = (0, 0, 255)
            overlay.append(f)
        write(d / "overlay.mp4", overlay, fps)
        if a.pose_only:
            continue

        import torch, dreamidv_wan
        from dreamidv_wan.configs import WAN_CONFIGS, SIZE_CONFIGS
        if model is None:
            print("loading model...", flush=True)
            model = dreamidv_wan.DreamIDV(config=WAN_CONFIGS["swapface"], checkpoint_dir=str(R / "models/wan2.1-1.3B"),
                                          dreamidv_ckpt=str(X / "weights/dreamidv.pth"), device_id=0, rank=0)
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        video = model.generate("chang face", [str(d / "input.mp4"), str(mask), str(d / "ref.png"), str(pose)],
                               size=SIZE_CONFIGS["832*480"], frame_num=len(frames), shift=5.0,
                               sample_solver="unipc", sampling_steps=a.steps, guide_scale_img=a.guide,
                               seed=a.seed, offload_model=True)
        rgb = ((video.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()[:N]
        res = [f[:, :, ::-1] for f in rgb]
        write(d / "result_hr.mp4", res, fps)

        # back to source size (pasting the crop into the original frame if one was used)
        feather = max(2, int(min(cw, ch) * 0.08))
        alpha = np.ones((ch, cw), np.float32)
        if _c:
            alpha[:] = 0
            alpha[feather:-feather, feather:-feather] = 1
            alpha = cv2.GaussianBlur(alpha, (0, 0), feather / 2)
        alpha = alpha[..., None]
        outs = []
        for orig, gen in zip(src, res):
            gen = cv2.resize(gen, (cw, ch), interpolation=cv2.INTER_AREA)
            f = orig.copy()
            f[y0:y0 + ch, x0:x0 + cw] = (alpha * gen + (1 - alpha) * f[y0:y0 + ch, x0:x0 + cw]).astype(np.uint8)
            outs.append(f)
        write(final, outs, fps)

        cols = [("original", src), ("current AnonNET2", current_anonnet2(clip, N)), ("new", outs)]
        size = (512, round(512 * h / w) // 2 * 2)
        grid = []
        for i in range(N):
            tiles = []
            for name, c in cols:
                if c is None:
                    continue
                tile = cv2.resize(c[i], size, interpolation=cv2.INTER_CUBIC)
                cv2.putText(tile, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                tiles.append(tile)
            grid.append(np.hstack(tiles))
        (X / "compare").mkdir(exist_ok=True)
        write(X / "compare" / f"{a.out_name}_{clip}.mp4", grid, fps)
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"ok: {time.time() - t0:.0f}s, peak VRAM {peak:.1f} GB", flush=True)
        (OUT / f"{clip}.peak").write_text(f"{peak:.1f}")
    except Exception:
        traceback.print_exc()
        failed.append(clip)

print(f"\nfinished {len(clips)} | failed: {failed or 'none'}")
sys.exit(1 if failed else 0)
