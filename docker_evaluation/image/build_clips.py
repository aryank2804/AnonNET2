#!/usr/bin/env python3
"""Cuts the VEIL-Bench clips from the original datasets, which every user downloads themselves (their licences do not
allow passing the clips on). The clip lists and start times are the frozen ones in /opt/veilbench/sets; for every set the
cut is the same ffmpeg command as the script that made the set on the cluster :

  256     VoxCeleb2 dev+test, first 81 frames of each utterance       cut_v3.py
  side    VoxCeleb2 test, 81 frames from the start frame in            cut_windows.py / window_extract.py (public repo)
          windows_756.json (whole video if it is shorter)
  mead    MEAD, neutral level 1, first 81 frames at 25 fps             mead_select.py
  ava     AVA-ActiveSpeaker val videos, 81 frames at 25 fps from       ava_select.py
          start_s, even width/height
  hdtf    HDTF (HDTF-RGB videos), first 81 frames at 25 fps            the 13 Dec selection command
  pexels  Pexels videos (HumanVid links, downloaded here), 81 frames   select_pexels.py
          at 25 fps from window_start, long side at most 1280 px
  tiktok  HDNet TikTok dataset compilation videos, 81 frames at 25     select_tiktok3.py
          fps from window_start, central 9:16 crop of landscape videos

  build_clips.py SET [SET ...]      sources under /data (see README), clips to /bench/<set>/clips_81f
A clip already there is kept. Every clip must come out with the cluster's frame count, or it is reported."""
import csv, json, os, subprocess, sys, urllib.request
from pathlib import Path

import cv2

SETS = Path(os.environ.get("VEIL_SETS", "/opt/veilbench/sets"))
DATA = Path(os.environ.get("DATA", "/data"))
BENCH = Path(os.environ.get("BENCH", "/bench"))
FF = os.environ.get("FFMPEG", "ffmpeg")
UA = {"User-Agent": "Mozilla/5.0 (VEIL-Bench clip builder)"}


def frames(path):
    cap, n = cv2.VideoCapture(str(path)), 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip().splitlines()[-1] if p.stderr.strip() else f"ffmpeg exit {p.returncode}")


def need(path, what):
    if not path.exists():
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


# ---------------- one function per set: (clip, row) -> writes dst ----------------
def vox_256(row, dst):
    vox = DATA / "voxceleb2"
    cid, spk, sess = row["clip"], row["id"], row["session"]
    utt = cid[len(f"{spk}__{sess}__"):]
    src = need((vox / "dev/mp4" if row["source"] == "dev" else vox / "mp4") / spk / sess / f"{utt}.mp4", "VoxCeleb2 video")
    run([FF, "-y", "-loglevel", "error", "-i", str(src), "-frames:v", "81", "-c:v", "libx264", "-crf", "18", "-an", str(dst)])
    return 81


WINDOWS = None


def vox_side(row, dst):
    global WINDOWS
    if WINDOWS is None:
        WINDOWS = json.loads((SETS / "side/windows_756.json").read_text())
    cid = row["clip"]
    p = cid.split("__")
    src = need(DATA / "voxceleb2/mp4" / p[0] / p[1] / f"{p[2]}.mp4", "VoxCeleb2 test video")
    cap = cv2.VideoCapture(str(src))
    fps, total = cap.get(cv2.CAP_PROP_FPS) or 25.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    start, n = (0, total) if total <= 81 else (int(WINDOWS[cid]), 81)
    run([FF, "-y", "-ss", f"{start / fps:.6f}", "-i", str(src), "-frames:v", str(n), "-c:v", "libx264", "-crf", "18",
         "-an", str(dst)])
    return int(row.get("frames") or n)


def mead(row, dst):
    actor, view, stem = row["clip"].split("__")
    src = need(DATA / "mead" / actor / "video" / view / "neutral" / "level_1" / f"{stem}.mp4", "MEAD video")
    run([FF, "-nostdin", "-y", "-loglevel", "error", "-i", str(src), "-vf", "fps=25", "-frames:v", "81",
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(dst)])
    return 81


def ava(row, dst):
    src = need(DATA / "ava" / row["source_video"], "AVA video")
    run([FF, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{float(row['start_s']):.3f}", "-i", str(src),
         "-vf", "fps=25,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-frames:v", "81",
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(dst)])
    return 81


def pexels(row, dst):
    vid = row["clip"].split("__", 1)[1]
    raw = DATA / "pexels" / f"{vid}.mp4"
    if not raw.exists():
        raw = BENCH / "_downloads/pexels" / f"{vid}.mp4"
        if not raw.exists():
            raw.parent.mkdir(parents=True, exist_ok=True)
            part = raw.with_suffix(".part")
            with urllib.request.urlopen(urllib.request.Request(row["source"], headers=UA), timeout=120) as r, open(part, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            part.rename(raw)
    LONG = 1280
    vf = f"fps=25,scale='trunc(iw*min(1,{LONG}/max(iw,ih))/2)*2':'trunc(ih*min(1,{LONG}/max(iw,ih))/2)*2'"
    run([FF, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{float(row['window_start']):.3f}", "-i", str(raw), "-vf", vf,
         "-frames:v", "81", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(dst)])
    return 81


def tiktok(row, dst):
    src = need(DATA / "tiktok" / row["video"] / "YouTube.mp4", "TikTok dataset video")
    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    cw = int(h * 9 / 16) // 2 * 2                                      # find_crop() of select_tiktok3.py
    crop = [(w - cw) // 2, cw] if w > 1.2 * cw else None
    if bool(crop) != (row["cropped"] == "1"):
        raise RuntimeError(f"source is {w}x{h}: crop decision differs from the cluster's (cropped={row['cropped']})")
    vf = (f"crop={crop[1]}:ih:{crop[0]}:0," if crop else "") + "fps=25,scale=trunc(iw/2)*2:trunc(ih/2)*2"
    run([FF, "-nostdin", "-loglevel", "error", "-y", "-ss", f"{float(row['window_start']):.3f}", "-i", str(src),
         "-vf", vf, "-frames:v", "81", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(dst)])
    return 81


def hdtf(row, dst):
    src = need(DATA / "hdtf" / row["source"], "HDTF video")
    run([FF, "-y", "-loglevel", "error", "-i", str(src), "-r", "25", "-frames:v", "81", "-c:v", "libx264",
         "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(dst)])
    return 81


def rows_of(s):
    if s == "256":
        return list(csv.DictReader(open(SETS / "256/v3_selection.csv"))), vox_256
    if s in ("mead", "side"):
        return list(csv.DictReader(open(SETS / s / "selection.csv"))), mead if s == "mead" else vox_side
    if s == "ava":
        return [{"clip": c["id"], **c} for c in json.loads((SETS / "ava/selection_v2.json").read_text())["clips"]], ava
    if s in ("pexels", "tiktok"):
        return list(csv.DictReader(open(SETS / s / "selection.csv"))), pexels if s == "pexels" else tiktok
    if s == "hdtf":       # selection.txt: paths relative to HDTF-RGB; the clip keeps the file name
        return [{"clip": Path(p).stem, "source": p} for p in (SETS / "hdtf/selection.txt").read_text().split()], hdtf
    sys.exit(f"unknown set {s}; sets: 256 mead side ava hdtf pexels tiktok")


def main():
    sets = sys.argv[1:] or sys.exit(__doc__)
    bad_total = 0
    for s in sets:
        rows, cut = rows_of(s)
        out = BENCH / s / "clips_81f"
        out.mkdir(parents=True, exist_ok=True)
        ok = have = 0
        bad = []
        for i, r in enumerate(rows, 1):
            dst = out / f"{r['clip']}.mp4"
            if dst.exists():
                have += 1
                continue
            tmp = dst.with_name(dst.stem + ".part.mp4")
            try:
                want = cut(r, tmp)
                n = frames(tmp)
                if n != want:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"{n} frames, the cluster's clip has {want}")
                tmp.rename(dst)
                ok += 1
            except Exception as e:
                tmp.unlink(missing_ok=True)
                bad.append(f"{r['clip']}: {e}")
            if i % 50 == 0:
                print(f"  {s}: {i}/{len(rows)}", flush=True)
        print(f"{s}: {ok} cut, {have} already there, {len(bad)} failed, of {len(rows)} -> {out}", flush=True)
        for b in bad[:15]:
            print("   ", b)
        if len(bad) > 15:
            print(f"    ... and {len(bad) - 15} more")
        bad_total += len(bad)
    sys.exit(1 if bad_total else 0)


if __name__ == "__main__":
    main()
