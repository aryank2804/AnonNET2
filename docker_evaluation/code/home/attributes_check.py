#!/usr/bin/env python3
"""Are age, gender and ethnicity kept? DeepFace (not FaceXFormer, which the pipeline itself uses)
on the original and on every anonymised version of the 256. Env: anonnet. Resumable.
  python attributes_check.py"""
import collections, csv, json, os
from pathlib import Path
import cv2, numpy as np
from deepface import DeepFace

R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
W = R / "anon2v3"
CACHE = W / "attributes"; CACHE.mkdir(parents=True, exist_ok=True)
FOLDERS = {"original": R / "veilv3/clips_81f", "original (other frames)": R / "veilv3/clips_81f",
           "ours": W / "swaps", "AnonNET": W / "anonnet_videos", "inswapper": W / "inswapper_256",
           "DeepPrivacy2": W / "deepprivacy2_256", "CIAGAN": W / "ciagan_256",
           "ablation A": W / "ablA_256", "blur": W / "blur_256", "pixelation": W / "pixelation_256"}
clips = (R / "veilv3/run256.txt").read_text().split()
truth = {r["id"]: r["gender"] for r in csv.DictReader(open(R / "veilv3/v3_labels.csv"))}
owner = {r["clip"]: r["id"] for r in csv.DictReader(open(R / "veilv3/v3_selection.csv"))}

def analyze(img):
    kw = dict(actions=["age", "gender", "race"], enforce_detection=False, detector_backend="retinaface")
    try:
        r = DeepFace.analyze(img, silent=True, **kw)
    except TypeError:
        r = DeepFace.analyze(img, **kw)
    r = r[0] if isinstance(r, list) else r
    g = r.get("dominant_gender") or r.get("gender")
    reg = r.get("region") or {}
    whole = reg.get("w", 0) >= img.shape[1] - 1 and reg.get("h", 0) >= img.shape[0] - 1
    return {"age": float(r["age"]), "gender": "Male" if str(g).lower() in ("man", "male") else "Female",
            "race": {k: float(v) for k, v in r["race"].items()}, "found": not whole}

def predict(path, idx):
    cap, out, i = cv2.VideoCapture(str(path)), [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in idx:
            out.append(analyze(f))
        i += 1
    if not out:
        return None
    use = [p for p in out if p["found"]] or out
    race = collections.Counter()
    for p in use:
        race.update(p["race"])
    return {"age": float(np.median([p["age"] for p in use])),
            "gender": collections.Counter(p["gender"] for p in use).most_common(1)[0][0],
            "race": max(race, key=race.get), "found": sum(p["found"] for p in out), "frames": len(out)}

pred = {}
for name, folder in FOLDERS.items():
    have = [c for c in clips if (folder / f"{c}.mp4").exists()]
    if not have:
        print(f"{name}: no videos, skipped"); continue
    if len(have) < float(__import__("os").environ.get("MIN_SHARE", "0.9")) * len(clips) and not name.startswith("original"):
        print(f"{name}: only {len(have)} of {len(clips)} videos, left out (rerun when it is finished)"); continue
    store = CACHE / (name.replace(" ", "_").replace("(", "").replace(")", "") + ".json")
    done = json.loads(store.read_text()) if store.exists() else {}
    idx = {10, 30, 50, 70} if name.endswith("frames)") else {0, 20, 40, 60, 80}
    stamp = {c: int((folder / f"{c}.mp4").stat().st_mtime) for c in have}
    new = [c for c in have if c not in done or (done[c] or {}).get("stamp") != stamp[c]]   # redone videos are redone here
    print(f"{name}: {len(have)} videos, {len(new)} to do", flush=True)
    for n, c in enumerate(new, 1):
        done[c] = predict(folder / f"{c}.mp4", idx)
        if done[c]:
            done[c]["stamp"] = stamp[c]
        if n % 20 == 0 or n == len(new):
            tmp = store.with_suffix(".tmp"); tmp.write_text(json.dumps(done)); tmp.replace(store)
            print(f"  {n}/{len(new)}", flush=True)
    pred[name] = {c: done[c] for c in have if done.get(c)}

# one common set of clips, so every row is comparable
common = sorted(set.intersection(*(set(p) for p in pred.values())))
by_id = collections.defaultdict(list)
for k, c in enumerate(common):
    by_id[owner[c]].append(k)
ids = sorted(by_id)
rng = np.random.default_rng(0)
draws = [np.concatenate([by_id[ids[i]] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(1000)]

def cell(v, scale=100, unit="%"):
    v = np.asarray(v, float)
    lo, hi = np.percentile([v[d].mean() for d in draws], [2.5, 97.5])
    return f"{v.mean()*scale:5.1f}{unit} [{lo*scale:.1f}, {hi*scale:.1f}]"

ref = pred["original"]
lines = [f"{len(common)} clips that every row has, {len(ids)} people. 'same' and 'off by' compare with DeepFace on the original.",
         f"{'':24s}{'age off by (years)':24s}{'gender same':22s}{'ethnicity same':22s}{'gender right (true label)':28s}face found"]
for name, p in pred.items():
    a = "-" if name == "original" else cell([abs(p[c]["age"] - ref[c]["age"]) for c in common], 1, "")
    g = "-" if name == "original" else cell([p[c]["gender"] == ref[c]["gender"] for c in common])
    r = "-" if name == "original" else cell([p[c]["race"] == ref[c]["race"] for c in common])
    t = cell([p[c]["gender"] == truth[owner[c]] for c in common])
    found = sum(p[c]["found"] for c in common) / max(1, sum(p[c]["frames"] for c in common))
    lines.append(f"{name:24s}{a:24s}{g:22s}{r:22s}{t:28s}{found:.0%}")
(CACHE / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
