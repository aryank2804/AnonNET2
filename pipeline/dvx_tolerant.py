import importlib, math, os, sys
from pathlib import Path
import numpy as np

R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
MAX_GAP = int(os.environ.get("DVX_MAX_GAP", "8"))

def _mix(a, b, t):
    out = dict(a)
    for k in ("lmks", "lmks3d", "trans_mat"):
        out[k] = (1 - t) * np.asarray(a[k]) + t * np.asarray(b[k])
    out["bs"] = list((1 - t) * np.asarray(a["bs"]) + t * np.asarray(b["bs"]))
    return out

def fill_gaps(res, max_gap=MAX_GAP):
    assert any(r is not None for r in res), "no face detected in any frame"
    res, gaps, i = list(res), [], 0
    while i < len(res):
        if res[i] is not None:
            i += 1
            continue
        j = i
        while j < len(res) and res[j] is None:
            j += 1
        n = j - i
        assert n <= max_gap, f"face lost for {n} frames ({i}-{j - 1}), more than {max_gap}: not swapped safely"
        a, b = (res[i - 1] if i > 0 else None), (res[j] if j < len(res) else None)
        for k in range(i, j):
            if a is None or b is None:
                res[k] = dict(b if a is None else a)
            else:
                res[k] = _mix(a, b, (k - i + 1) / (n + 1))
        gaps.append((i, n))
        i = j
    return res, gaps

def _extract_all(frames_bgr, extractor):
    out = []
    for f in frames_bgr:
        try:
            r = extractor(f)
        except Exception:
            r = None
        if r is not None:
            r["width"], r["height"] = f.shape[1], f.shape[0]
        out.append(r)
    return out

def get_video_npy(video_path, extractor=None):
    import cv2, imageio
    if extractor is None:
        extractor = importlib.import_module("express_adaption.get_video_npy").lmk_extractor
    frames = [cv2.cvtColor(np.array(f), cv2.COLOR_RGB2BGR) for f in imageio.get_reader(video_path)]
    res, gaps = fill_gaps(_extract_all(frames, extractor))
    if gaps:
        with open(R / "dvx/gaps.log", "a") as fh:
            fh.write(f"{Path(video_path).parent.name}\t{gaps}\n")
        print(f"filled face gaps (start, length): {gaps}", flush=True)
    return res

def scan(list_file):
    import cv2
    sys.path.insert(0, str(R / "dvx/DreamID-V")); os.chdir(R / "dvx/DreamID-V")
    from express_adaption.media_pipe.mp_utils import LMKExtractor
    ex, V, csv = LMKExtractor(), R / "veilbench/clips_756", R / "dvx/mp_scan.csv"
    seen = {l.split(",")[0] for l in open(csv)} if csv.exists() else set()
    out = open(csv, "a")
    if not seen:
        out.write("clip,frames,missing,longest_gap\n")
    for c in [l.strip() for l in open(list_file) if l.strip()]:
        if c in seen:
            continue
        cap, miss, run, longest, n = cv2.VideoCapture(str(V / f"{c}.mp4")), 0, 0, 0, 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            h, w = f.shape[:2]
            s = math.sqrt(832 * 480 / (w * h))
            f = cv2.resize(f, (int(w * s) // 16 * 16, int(h * s) // 16 * 16), interpolation=cv2.INTER_LANCZOS4)
            try:
                r = ex(f)
            except Exception:
                r = None
            n += 1
            run = 0 if r is not None else run + 1
            miss += r is None
            longest = max(longest, run)
        out.write(f"{c},{n},{miss},{longest}\n"); out.flush()
    print("scan done ->", csv)

if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "scan":
    scan(sys.argv[2])
