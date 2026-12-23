#!/usr/bin/env python3
"""Shared paths, the job queue and video helpers. Imported by every script in this folder."""
import json, os, socket, subprocess, threading, time, traceback
from pathlib import Path

R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
W = R / "anon2v3"
V = R / "veilv3"
T = R / "tbiom"                      # everything new is written here (plus the new baseline video folders in anon2v3)
ORIG = V / "clips_81f"
WEIGHTS = T / "weights"

METHODS = {"original": ORIG, "ours": W / "swaps", "anonnet": W / "anonnet_videos",
           "inswapper": W / "inswapper_256", "deepprivacy2": W / "deepprivacy2_256", "fams": W / "fams_256",
           "falco": W / "falco_256", "ciagan": W / "ciagan_256", "ablA": W / "ablA_256", "blur": W / "blur_256",
           "pixelation": W / "pixelation_256"}


def clips():
    c = (V / "run256.txt").read_text().split()
    limit = int(os.environ.get("LIMIT", 0))
    return c[:limit] if limit else c


def available(method):
    """Listed clips that have a video for this method."""
    return [c for c in clips() if (METHODS[method] / f"{c}.mp4").exists()]


def methods_present():
    names = os.environ.get("METHODS", "").split() or list(METHODS)
    bad = [n for n in names if n not in METHODS]
    if bad:
        raise SystemExit(f"unknown method(s) {bad}; known: {list(METHODS)}")
    return [n for n in names if available(n)]


# ---------------- job queue: any number of processes, on any nodes, can run the same command ----------------
STALE = 300   # a lock that has not been refreshed for this many seconds belongs to a dead worker


class Lock:
    def __init__(self, path):
        self.path, self.stop = Path(path), threading.Event()

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.path.mkdir()
        except FileExistsError:
            try:
                if time.time() - self.path.stat().st_mtime < STALE:
                    return False
                dead = self.path.with_name(f"{self.path.name}.dead-{socket.gethostname()}-{os.getpid()}")
                self.path.rename(dead)       # only one worker can win this rename
                dead.rmdir()
                self.path.mkdir()
            except OSError:
                return False
        threading.Thread(target=self._beat, daemon=True).start()
        return True

    def _beat(self):
        while not self.stop.wait(30):
            try:
                os.utime(self.path)
            except OSError:
                return

    def release(self):
        self.stop.set()
        try:
            self.path.rmdir()
        except OSError:
            pass


def work(keys, done, fn, qdir, name):
    """Run fn(key) for every key that is neither done() nor being done by another live worker."""
    qdir = Path(qdir)
    (qdir / "failed").mkdir(parents=True, exist_ok=True)
    n_ok = n_bad = in_a_row = 0
    for k in keys:
        if done(k):
            continue
        lock = Lock(qdir / "locks" / k)
        if not lock.acquire():
            continue
        try:
            if done(k):
                continue
            t = time.time()
            fn(k)
            n_ok += 1
            in_a_row = 0
            (qdir / "failed" / f"{k}.txt").unlink(missing_ok=True)
            print(f"[{name}] ok {k} ({time.time() - t:.0f}s)", flush=True)
        except Exception:
            n_bad += 1
            in_a_row += 1
            (qdir / "failed" / f"{k}.txt").write_text(traceback.format_exc())
            print(f"[{name}] FAILED {k}\n{traceback.format_exc()}", flush=True)
            if in_a_row >= 5 and n_ok == 0:
                raise SystemExit(f"[{name}] the first 5 clips all failed: something is wrong, stopping")
        finally:
            lock.release()
    print(f"[{name}] worker finished: {n_ok} done, {n_bad} failed", flush=True)


def write_atomic(path, writer):
    """writer(tmp_path) creates the file; it appears under its real name only when complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp-{socket.gethostname()}-{os.getpid()}{path.suffix}")
    writer(tmp)
    os.replace(tmp, path)


def write_json(path, obj):
    write_atomic(path, lambda t: t.write_text(json.dumps(obj)))


# ---------------- video ----------------
def read_video(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError(f"cannot read {path}")
    return frames, fps


def save_video(path, frames, fps):
    """BGR frames -> H.264 crf 18, the same setting as the source clips."""
    h, w = frames[0].shape[:2]

    def writer(tmp):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-an", str(tmp)],
                       input=b"".join(x.tobytes() for x in frames), check=True)
    write_atomic(path, writer)


def seed_of(clip):
    import hashlib
    return int(hashlib.sha256(clip.encode()).hexdigest()[:8], 16)
