#!/usr/bin/env python3
"""Results split by head angle, face size, gender, ethnicity and age, plus a frame-level leak rate. Reads only what the
paper's tests already wrote ($R/tbiom/raw/{posexpr,qalign,vbench,embed}); the one thing it may run is the face detector,
once per original clip, to measure how large the face is in the frame (cached).
  leak     share of a video's frames in which AdaFace (or MagFace) still matches the original person: cosine to the
           original clip's mean embedding above the threshold that accepts 1% of impostors (other people's originals).
           Needs identity labels, so MEAD, side and the 256 only.
  Same clips for every method in a table (methods with under MIN_SHARE of the clips are left out), 95% ranges and
  'ours minus X' resample people.
  python stratify.py SET [--no-measure]        SET: 256 mead side ava hdtf.   Env a2.   Output: $R/anon2v3/stratify/SET/"""
import argparse, collections, csv, json, os, sys
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("set", choices=["256", "mead", "side", "ava", "hdtf", "pexels", "tiktok"])
ap.add_argument("--no-measure", action="store_true", help="do not run the face detector for face size")
args = ap.parse_args()
S = args.set
R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
W = R / "anon2v3"
MIN_SHARE = float(os.environ.get("MIN_SHARE", "0.8"))
if S == "256":
    RAW, V, ATT = R / "tbiom/raw", R / "veilv3", W / "attributes/original.json"
else:
    F = R / "evalfake" / S
    RAW, V, ATT = F / "tbiom/raw", F / "veilv3", F / "anon2v3/attributes/original.json"
OUT = W / "stratify" / S
OUT.mkdir(parents=True, exist_ok=True)
for p in (RAW / "posexpr", V / "run256.txt", V / "v3_selection.csv"):
    if not p.exists():
        sys.exit(f"missing: {p}")
clips = V.joinpath("run256.txt").read_text().split()
sel = {r["clip"]: r for r in csv.DictReader(open(V / "v3_selection.csv"))}
ident = {c: sel[c]["id"] if c in sel else c for c in clips}
has_ids = any(ident[c] != c for c in clips)
labels = {}
if (V / "v3_labels.csv").exists():
    labels = {r["id"]: r["gender"] for r in csv.DictReader(open(V / "v3_labels.csv"))}
CORE = ["ours", "anonnet", "inswapper", "deepprivacy2", "ciagan", "blur", "pixelation"]
NO_ID = {"blur", "pixelation"}                                # a surrogate-face measure means nothing there


def jload(test, m, c):
    p = RAW / test / m / f"{c}.json"
    return json.loads(p.read_text()) if p.exists() else None


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


# ---------- per clip, per method numbers ----------
emb = {}
for m in ["original"] + CORE:
    for c in clips:
        p = RAW / "embed" / m / f"{c}.npz"
        if p.exists():
            z = np.load(p)
            if len(z["idx"]) >= 1:
                emb[m, c] = {"ada": unit(z["adaface"]), "mag": unit(z["magface"]), "n": int(z["n_frames"]), "k": len(z["idx"])}
tau = {}
orig_mean = {mod: {c: unit(emb["original", c][mod].mean(0)) for c in clips if ("original", c) in emb} for mod in ("ada", "mag")}
if has_ids and orig_mean["ada"]:
    for mod in ("ada", "mag"):
        cl = sorted(orig_mean[mod])
        M = np.stack([orig_mean[mod][c] for c in cl]); ids = np.array([ident[c] for c in cl])
        imp = []
        for i, c in enumerate(cl):
            E = emb["original", c][mod]; E = E[np.linspace(0, len(E) - 1, min(8, len(E))).astype(int)]
            s = E @ M[ids != ident[c]].T
            imp.append(s.ravel())
        tau[mod] = float(np.percentile(np.concatenate(imp), 99))
    print(f"leak thresholds (accept 1% of impostors): AdaFace {tau['ada']:.3f}, MagFace {tau['mag']:.3f}", flush=True)

X = {}                                                         # (method, clip) -> metrics
yaw0 = {}
for m in CORE:
    for c in clips:
        r = {}
        pe = jload("posexpr", m, c)
        if pe:
            r["pose"] = (pe["yaw_err"] + pe["pitch_err"] + pe["roll_err"]) / 3
            r["expr"] = pe["expr_err"] if pe.get("expr_err") is not None else np.nan
            yaw0.setdefault(c, pe["orig_abs_yaw"])
        qa = jload("qalign", m, c)
        if qa:
            r["qual"], r["aes"] = qa["quality"], qa["aesthetics"]
        vb = jload("vbench", m, c)
        if vb:
            r["subj"] = vb["subject_consistency"]
        e = emb.get((m, c))
        if e:
            r["found"] = e["k"] / max(e["n"], 1)
            n = len(e["ada"])
            if n >= 2 and m not in NO_ID:
                s = e["ada"].sum(0); r["idc"] = float((s @ s - n) / (n * (n - 1)))
            for mod, key in (("ada", "leakA"), ("mag", "leakM")):
                if mod in tau and c in orig_mean[mod]:
                    hit = e[mod] @ orig_mean[mod][c] > tau[mod]
                    r[key] = float(hit.mean()); r[key + "_any"] = float(hit.any())
        if r:
            X[m, c] = r
NEED = ("pose", "expr", "qual", "aes", "subj", "found")
use = [m for m in CORE if sum(all(k in X.get((m, c), {}) for k in ("pose", "qual", "subj", "found")) for c in clips) >= MIN_SHARE * len(clips)]
left_out = [m for m in CORE if m not in use]
common = [c for c in clips if all(all(k in X.get((m, c), {}) for k in ("pose", "qual", "subj", "found")) for m in use)]
if "ours" not in use or not common:
    sys.exit(f"nothing to compare: methods used {use}, common clips {len(common)}")
print(f"{S}: methods {use}; left out (under {MIN_SHARE:.0%} of the clips): {left_out or 'none'}; {len(common)} common clips", flush=True)

# ---------- face size in the frame (measured once on the original clips) ----------
fs_file = OUT / "face_size.json"
fsz = json.loads(fs_file.read_text()) if fs_file.exists() else {}
todo = [c for c in common if c not in fsz]
if todo and not args.no_measure:
    import cv2
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    for n, c in enumerate(todo, 1):
        cap = cv2.VideoCapture(str(V / "clips_81f" / f"{c}.mp4")); cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
        ok, fr = cap.read(); cap.release()
        if not ok:
            fsz[c] = None; continue
        h, w = fr.shape[:2]
        faces = app.get(cv2.copyMakeBorder(fr, 100, 100, 100, 100, cv2.BORDER_CONSTANT))
        if not faces:
            fsz[c] = None; continue
        b = max(faces, key=lambda z: (z.bbox[2] - z.bbox[0]) * (z.bbox[3] - z.bbox[1])).bbox
        fsz[c] = {"w_rel": float((b[2] - b[0]) / w), "h_rel": float((b[3] - b[1]) / h)}
        if n % 50 == 0:
            fs_file.write_text(json.dumps(fsz)); print(f"  face size {n}/{len(todo)}", flush=True)
    fs_file.write_text(json.dumps(fsz))

# ---------- strata ----------
att = json.loads(ATT.read_text()) if ATT.exists() else {}
strata = {"all clips": {c: "all" for c in common}}
yb = lambda y: "<=15 deg" if y <= 15 else "15-30 deg" if y <= 30 else "30-45 deg" if y <= 45 else ">45 deg"
strata["head angle (original clip)"] = {c: yb(yaw0[c]) for c in common if c in yaw0}
sz = {c: fsz[c]["w_rel"] for c in common if fsz.get(c)}
note = []
if len(sz) >= 12:
    q1, q2 = np.percentile(list(sz.values()), [33.3, 66.7])
    strata[f"face width / frame width (small < {q1:.2f} <= medium < {q2:.2f} <= large)"] = {c: "small" if v < q1 else "medium" if v < q2 else "large" for c, v in sz.items()}
else:
    note.append("face size: not measured (run without --no-measure on a node with insightface)")
if att and any(c in att and att[c] for c in common):
    g = {}
    for c in common:
        t = labels.get(ident[c], "n/a")
        if t in ("Male", "Female"):
            g[c] = t
        elif att.get(c):
            g[c] = att[c]["gender"] + " (DeepFace)"
    strata["gender"] = g
    race = {c: att[c]["race"] for c in common if att.get(c)}
    cnt = collections.Counter(race.values())
    strata["ethnicity (DeepFace on the original)"] = {c: (r if cnt[r] >= 8 else "other (fewer than 8 clips)") for c, r in race.items()}
    strata["age (DeepFace on the original)"] = {c: "<30" if att[c]["age"] < 30 else "30-45" if att[c]["age"] <= 45 else ">45" for c in common if att.get(c)}
else:
    note.append(f"gender, ethnicity, age: no attributes of the originals yet ({ATT})")

COLS = [("pose", "pose MAE", 2), ("expr", "expr err", 3), ("qual", "Q-Align", 2), ("aes", "aesthetic", 2), ("subj", "VB subj", 4),
        ("idc", "ID consist", 3), ("found", "face found", 2), ("leakA", "leak Ada", 3), ("leakM", "leak Mag", 3), ("leakA_any", "clips leaking", 2)]
rng = np.random.default_rng(0)


def mean(m, cl, k):
    v = np.array([X[m, c].get(k, np.nan) for c in cl], float)
    return np.nan if np.isnan(v).all() else float(np.nanmean(v))


def diff_ci(m1, m2, cl, k):
    v = np.array([X[m1, c].get(k, np.nan) - X[m2, c].get(k, np.nan) for c in cl], float)
    if np.isnan(v).any():
        return None
    g = collections.defaultdict(list)
    for i, c in enumerate(cl):
        g[ident[c]].append(i)
    keys = sorted(g)
    if len(keys) < 5:
        return None
    d = [v[np.concatenate([g[keys[i]] for i in rng.integers(0, len(keys), len(keys))])].mean() for _ in range(500)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return v.mean(), lo, hi


lines = [f"set {S}: {len(common)} clips that {', '.join(use)} all have" + (f"; left out: {', '.join(left_out)}" if left_out else "")
         + f"; people {len({ident[c] for c in common})}.",
         "pose/expression error: lower is better. Q-Align, aesthetic, VBench subject, ID consistency, face found: higher is better.",
         "leak Ada / leak Mag: share of frames still matched to the original person at 1% impostor acceptance (lower is better)." if tau
         else "leak: not computed (this set has no identity labels).", *note]
csv_rows = []
for sname, lab in strata.items():
    groups = collections.OrderedDict()
    for c in common:
        if c in lab:
            groups.setdefault(lab[c], []).append(c)
    lines += ["", f"######## {sname}"]
    for gname in sorted(groups):
        cl = groups[gname]
        lines += ["", f"-- {gname}   (n = {len(cl)} clips, {len({ident[c] for c in cl})} people)",
                  f"{'':13s}" + "".join(f"{h:>14s}" for k, h, d in COLS if any(k in X[m, c] for m in use for c in cl))]
        cols = [(k, h, d) for k, h, d in COLS if any(k in X[m, c] for m in use for c in cl)]
        for m in use:
            vals = [mean(m, cl, k) for k, h, d in cols]
            lines.append(f"{m:13s}" + "".join(f"{'-' if np.isnan(v) else format(v, '.' + str(d) + 'f'):>14s}" for v, (k, h, d) in zip(vals, cols)))
            csv_rows.append({"set": S, "stratum": sname, "group": gname, "method": m, "n": len(cl),
                             **{k: ("" if np.isnan(v) else round(v, 5)) for v, (k, h, d) in zip(vals, cols)}})
        if len(cl) >= 8:
            lines.append("ours minus X, with 95% range (people resampled):")
            for x in ("inswapper", "anonnet", "deepprivacy2", "ciagan"):
                if x in use:
                    cells = []
                    for k, h in (("pose", "pose MAE"), ("qual", "Q-Align"), ("idc", "ID consist"), ("leakA", "leak Ada")):
                        r = diff_ci("ours", x, cl, k)
                        cells.append(f"{h} " + ("-" if r is None else f"{r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]"))
                    lines.append(f"  vs {x:13s}" + "   ".join(cells))
(OUT / "summary.txt").write_text("\n".join(lines) + "\n")
if csv_rows:
    keys = sorted({k for r in csv_rows for k in r}, key=lambda k: (k not in ("set", "stratum", "group", "method", "n"), k))
    with open(OUT / "strata.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(csv_rows)
print("\n".join(lines))
print(f"\nsaved {OUT}/summary.txt and strata.csv")
