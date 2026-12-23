#!/usr/bin/env python3
"""quality_check.py on all CPU cores at once, then one table over the clips every method has.
The measurements are quality_check.py's own: it is run unchanged on small groups of clips. Env: bench. Resumable.
  python quality_fast.py swaps anonnet_videos blur_256 pixelation_256        (folders in $R/anon2v3)"""
import csv, hashlib, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
W = R / "anon2v3"
SCRIPT = W / "quality_check.py"
BASE = W / "quality_fast"
GROUP = 8
LABELS = [("yaw_err", "head pose error yaw (deg)", 1), ("pitch_err", "head pose error pitch (deg)", 1),
          ("roll_err", "head pose error roll (deg)", 1), ("mouth_follow", "mouth follows original", 2),
          ("eye_follow", "eyes follow original", 2), ("mouth_diff", "mouth opening difference", 3),
          ("gaze_diff", "gaze difference", 3), ("face_kept", "frames with face kept (%)", 1),
          ("bg_ssim", "background SSIM", 3), ("bg_psnr", "background PSNR (dB)", 1),
          ("sharpness_ratio", "face sharpness vs original", 2), ("flicker_ratio", "face flicker vs original", 2)]

folders = sys.argv[1:] or ["swaps", "anonnet_videos", "blur_256", "pixelation_256"]
clips = (R / "veilv3/run256.txt").read_text().split()
cores = len(os.sched_getaffinity(0))
code = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()[:12]

def link(src, dst):
    if not dst.exists():
        dst.symlink_to(src)

jobs, have = [], {}
for name in folders:
    have[name] = [c for c in clips if (W / name / f"{c}.mp4").exists()]
    print(f"{name}: {len(have[name])} of {len(clips)} videos", flush=True)
    for i in range(0, len(have[name]), GROUP):
        group = have[name][i:i + GROUP]
        stamp = code + " " + " ".join(f"{c}:{int((W / name / (c + '.mp4')).stat().st_mtime)}" for c in group)
        d = BASE / name / hashlib.sha256(stamp.encode()).hexdigest()[:16]     # redone videos give a new folder
        jobs.append((name, d, group))

def work(job):
    name, d, group = job
    if (d / "done").exists():
        return None
    # the script gets a private copy of $R, so that parallel runs never write the same result file
    (d / "anon2v3").mkdir(parents=True, exist_ok=True)
    link(R / "veilv3", d / "veilv3")
    link(R / "veilbench", d / "veilbench")
    (d / "clips.txt").write_text("\n".join(group) + "\n")
    env = dict(os.environ, R=str(d), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    p = subprocess.run([sys.executable, str(SCRIPT), str(d / "clips.txt"), str(W / name)],
                       env=env, capture_output=True, text=True)
    if p.returncode != 0 and "nothing to report" not in p.stdout + p.stderr:
        return f"{name}: " + (p.stdout + p.stderr)[-1500:]
    (d / "done").touch()
    return None

todo = [j for j in jobs if not (j[1] / "done").exists()]
print(f"{len(todo)} groups of up to {GROUP} clips to do, on {cores} cores", flush=True)
failed = []
with ThreadPoolExecutor(cores) as pool:
    for n, f in enumerate(as_completed([pool.submit(work, j) for j in todo]), 1):
        if f.result():
            failed.append(f.result())
            if len(failed) == 1:
                print("FIRST ERROR:\n" + failed[0], flush=True)
        print(f"  {n}/{len(todo)}", flush=True)
if failed:
    sys.exit(f"{len(failed)} groups failed (first error above). Run again to retry them.")

res = {}
for name in folders:
    res[name] = {}
    for _, d, _ in (j for j in jobs if j[0] == name):
        for f in (d / "anon2v3/quality").glob("*.csv"):
            res[name].update({r["clip"]: r for r in csv.DictReader(open(f))})
    if have[name]:
        out = W / "quality" / f"{name}_all.csv"; out.parent.mkdir(exist_ok=True)
        rows = list(res[name].values())
        if rows:
            w = csv.DictWriter(open(out, "w"), fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

use = [n for n in folders if have[n]]
# motion and picture numbers need a face; "face kept" counts a clip with no face at all as 0
videos = [c for c in clips if all(c in have[n] for n in use)]
measured = [c for c in videos if all(c in res[n] for n in use)]

def value(name, key, subset):
    if key == "face_kept":
        return 100 * np.mean([float(res[name][c][key]) if c in res[name] else 0.0 for c in videos])
    v = np.array([float(res[name][c][key]) for c in subset if res[name][c].get(key) not in (None, "")], float)
    return np.nanmean(v) if np.isfinite(v).any() else np.nan

lines = [f"motion and picture numbers: {len(measured)} clips where every method has a face; "
         f"face kept: all {len(videos)} clips that every method has",
         f"{'':30s}" + "".join(f"{n:>18s}" for n in use)]
for key, label, digits in LABELS:
    if any(key in next(iter(res[n].values()), {}) for n in use):
        lines.append(f"{label:30s}" + "".join(f"{value(n, key, measured):18.{digits}f}" for n in use))
lines.append(f"{'clips with no face at all':30s}" + "".join(f"{sum(c not in res[n] for c in videos):18d}" for n in use))
(BASE / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
