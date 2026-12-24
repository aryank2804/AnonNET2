"""Face landmarks for the swap, with two retries on missed frames before anything is guessed:
(1) a lower detection threshold, (2) the same with a black border around the frame.
Frames still missed are filled exactly as before ($R/dvx/tolerant.py: gaps up to 8, longer is refused)."""
import importlib, os, sys
from pathlib import Path
import numpy as np

R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
BORDERS = (0.25, 0.6)
_low = None

def unborder(r, w, h, px, py):
    """Convert a detection made on the bordered frame back to the original w x h frame."""
    wb, hb = w + 2 * px, h + 2 * py
    lmks = np.array(r["lmks"], dtype=float)
    lmks[:, 0] = (lmks[:, 0] * wb - px) / w
    lmks[:, 1] = (lmks[:, 1] * hb - py) / h
    lmks[:, 2] *= wb / w
    trans = np.array(r["trans_mat"], dtype=float)
    trans[2, :] *= h / hb          # same picture seen by the smaller camera: depth shrinks by h / hb
    return {**r, "lmks": lmks, "trans_mat": trans}

def low_threshold_extractor():
    global _low
    if _low is None:
        import mediapipe as mp
        from express_adaption.media_pipe import face_landmark, mp_utils
        _low = mp_utils.LMKExtractor()
        task = os.path.join(mp_utils.CUR_DIR, "mp_models/face_landmarker_v2_with_blendshapes.task")
        _low.detector = face_landmark.FaceLandmarker.create_from_options(face_landmark.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=task), running_mode=_low.mode,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1,
            min_face_detection_confidence=0.2, min_face_presence_confidence=0.2))
    return _low

def _try(ex, img):
    try:
        return ex(img)
    except Exception:
        return None

def detect(frame, normal, low):
    """(landmarks or None, which try found it)."""
    r = _try(normal, frame)
    if r is not None:
        return r, "normal"
    r = _try(low, frame)
    if r is not None:
        return r, "low"
    h, w = frame.shape[:2]
    for p in BORDERS:
        px, py = int(w * p), int(h * p)
        big = np.zeros((h + 2 * py, w + 2 * px, 3), dtype=frame.dtype)
        big[py:py + h, px:px + w] = frame
        r = _try(low, big)
        if r is not None:
            return unborder(r, w, h, px, py), "border"
    return None, "missed"

def get_video_npy(video_path, extractor=None, low=None, real_count=None):
    import cv2, imageio
    sys.path.append(str(R / "dvx"))
    from tolerant import fill_gaps
    if extractor is None:
        extractor = importlib.import_module("express_adaption.get_video_npy").lmk_extractor
    if low is None:
        low = low_threshold_extractor()
    res, how = [], []
    for f in imageio.get_reader(video_path):
        f = cv2.cvtColor(np.array(f), cv2.COLOR_RGB2BGR)
        r, stage = detect(f, extractor, low)
        if r is not None:
            r["width"], r["height"] = f.shape[1], f.shape[0]
        res.append(r)
        how.append(stage)
    if real_count is not None:
        # Repeated padding frames cannot extend a real tracking gap.
        padding = len(res) - real_count
        if padding < 0:
            raise RuntimeError("window input has fewer frames than expected")
        res, gaps = fill_gaps(res[:real_count])
        res.extend([res[-1]] * padding)
        how = how[:real_count]
    else:
        res, gaps = fill_gaps(res)
    counts = {k: how.count(k) for k in ("low", "border", "missed") if k in how}
    if counts:
        print(f"face rescued/filled frames: {counts} gaps: {gaps}", flush=True)
        with open(R / "anon2v3/rescue.log", "a") as fh:
            directory = Path(video_path).parent
            clip = directory.parents[2].name if real_count is not None else directory.name
            if real_count is not None:
                gaps = [(int(directory.parent.name) + start, length) for start, length in gaps]
            fh.write(f"{clip}\t{counts}\t{gaps}\n")
    return res
