#!/usr/bin/env python3
"""One JSON report per input video, from the files the pipeline steps leave behind. Env: flux.
  report.py R OUT_DIR CHECK_JSON SETTINGS_JSON
Leaves out on purpose: the ArcFace embedding and face crops of the person in the input (they stay in the work
folder, which is deleted after the run unless --keep-work)."""
import csv, json, sys
from pathlib import Path

R, out, check, settings = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()), \
    json.loads(Path(sys.argv[4]).read_text())
W = R / "work"
rc_file = Path(sys.argv[3]).parent / "step1.rc"          # exit code of gen_faces_sets.py, written by anonymize
step1_rc = int(rc_file.read_text().strip() or 0) if rc_file.exists() else 0
attrs = json.loads((W / "attrs.json").read_text()) if (W / "attrs.json").exists() else {}
log = {}
if (W / "faces_log.jsonl").exists():
    for line in (W / "faces_log.jsonl").read_text().splitlines():
        try:
            row = json.loads(line)
            log[row["clip"]] = row          # last try of each clip wins
        except Exception:
            pass
rescue = {}
if (R / "anon2v3/rescue.log").exists():
    for line in (R / "anon2v3/rescue.log").read_text().splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            rescue.setdefault(parts[0], []).append({"frames_rescued_or_filled": parts[1], "gaps_start_length": parts[2]})
crops = {}
if (R / "crops.csv").exists():
    crops = {r["clip"]: r for r in csv.DictReader(open(R / "crops.csv"))}

rows = []
for clip, c in check.items():
    rep = {"input": c["path"], "id": clip, "settings": settings, "input_check": {k: v for k, v in c.items() if k != "path"}}
    if not c["ok"]:
        rep["result"] = "refused"
        rep["reason"] = c["reason"]
    else:
        a = attrs.get(clip, {})
        rep["seen_in_input"] = {k: a.get(k) for k in ("gender", "race", "age_years")}
        if clip in log:
            rep["new_face"] = {k: log[clip].get(k) for k in ("prompt", "group", "passed", "sim", "tries", "seed")}
            rep["new_face"]["note"] = "sim: ArcFace cosine between the new face and the input person; must be < 0.3"
        if clip in crops:
            rep["crop_retry"] = {k: crops[clip][k] for k in ("left", "top", "right", "bottom")}
        if (R / "anon2v3/work/out" / clip).exists():            # step 2 ran for this clip
            rep["face_tracking"] = rescue.get(clip, "every frame found by MediaPipe directly")
        video = out / f"{clip}_anonymized.mp4"
        if (rc_file.parent / f"{clip}.video").is_file() and video.is_file():
            rep["result"] = "anonymized"
            rep["output"] = video.name
        elif clip not in log and step1_rc != 0:
            rep["result"] = "failed"
            rep["reason"] = "step 1 stopped with an error before making a face for this video; see the log"
        elif clip not in log or not log[clip].get("passed"):
            rep["result"] = "failed"
            rep["reason"] = ("no face found in the 5 frames step 1 looks at" if clip not in attrs else
                             "no new face passed the identity check (ArcFace < 0.3) in 5 tries")
        else:
            rep["result"] = "failed"
            rep["reason"] = "the swap refused this video (face lost for too many frames, also after the crop retry); see the log"
    (out / f"{clip}_report.json").write_text(json.dumps(rep, indent=1))
    rows.append((clip, rep["result"], rep.get("reason", "")))

print("\nResults")
for clip, res, why in rows:
    status = "Succeeded" if res == "anonymized" else "Failed"
    print(f"  {check[clip]['path']}: {status}{' - ' + why if why else ''}")
    peak = R / "anon2v3/out" / f"{clip}.peak"
    if peak.is_file():
        print(f"    DreamID-V peak GPU allocation: {peak.read_text()} GB")
    for label, suffix, marker in (("Video", "anonymized.mp4", "video"),
                                   ("Identity", "newface.png", "face"),
                                   ("Report", "report.json", None)):
        path = out / f"{clip}_{suffix}"
        if path.is_file() and (marker is None or (rc_file.parent / f"{clip}.{marker}").is_file()):
            print(f"    {label}: {path}")
sys.exit(0 if all(r[1] == "anonymized" for r in rows) else 3)
