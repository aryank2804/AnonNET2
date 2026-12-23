#!/usr/bin/env python3
"""Turns everything in $R/tbiom/raw into the paper's tables. CPU only (numpy).
Each table compares methods on the same clips: those every near-complete method (>= 90% of the list) has.
A method below 90% is shown on its own clips and marked with *. Higher EER = better privacy."""
import csv, json
import numpy as np
import common as C

SAMPLED = {0, 20, 40, 60, 80}                        # the frames the earlier privacy numbers used
MODELS = [("adaface", "adaface"), ("magface", "magface_bgr")]
NO_IDENTITY = {"blur", "pixelation"}                 # no surrogate face: "identity consistency" means nothing
BOOT = 500
lines, results = [], {}


def say(s=""):
    lines.append(s)
    print(s, flush=True)


def pick(data):
    """data: method -> {clip: value}. Returns (method -> clip list, set of partial methods)."""
    need = float(__import__("os").environ.get("MIN_SHARE", "0.9")) * len(C.clips())
    full = [m for m in data if len(data[m]) >= need]
    common = [c for c in C.clips() if all(c in data[m] for m in full)] if full else []
    sets = {m: common if m in full else [c for c in C.clips() if c in data[m]] for m in data}
    return sets, set(data) - set(full)


def load_json_dir(test):
    out = {}
    for m in C.METHODS:
        d = C.T / "raw" / test / m
        got = {c: json.loads((d / f"{c}.json").read_text()) for c in C.clips() if (d / f"{c}.json").exists()}
        if got:
            out[m] = got
    return out


def load_embeddings():
    out = {}
    for m in C.METHODS:
        d = C.T / "raw/embed" / m
        got = {}
        for c in C.clips():
            p = d / f"{c}.npz"
            if p.exists():
                z = np.load(p)
                if len(z["idx"]):
                    got[c] = {"idx": z["idx"], "adaface": z["adaface"], "magface": z["magface"]}
        if got:
            out[m] = got
    return out


def eer(gen, imp):
    g, i = np.sort(gen), np.sort(imp)
    th = np.sort(np.concatenate([g, i]))
    fnmr = np.searchsorted(g, th, side="left") / len(g)
    fmr = 1 - np.searchsorted(i, th, side="left") / len(i)
    k = np.argmin(np.abs(fnmr - fmr))
    return float((fnmr[k] + fmr[k]) / 2)


def unit(v):
    return v / np.linalg.norm(v)


def sampled(rec, model):
    keep = np.isin(rec["idx"], list(SAMPLED))
    return rec[model][keep]


def privacy(emb, ident, yawbin):
    if "original" not in emb:
        return say("privacy: no embeddings of the originals yet")
    emb = {m: {c: r for c, r in d.items() if np.isin(r["idx"], list(SAMPLED)).any()} for m, d in emb.items()}
    orig = emb["original"]
    sets, partial = pick(emb)
    sel = list(csv.DictReader(open(C.V / "v3_selection.csv")))
    for model, gname in MODELS:
        G3 = json.loads((C.V / "emb_v3" / f"{gname}_original.json").read_text())
        gal = {r["id"]: unit(np.mean(G3[r["clip"]]["embeddings"], 0)) for r in sel
               if r["role"] == "gallery" and G3.get(r["clip"], {}).get("embeddings")}
        gids = np.array(sorted(gal))
        GM = np.stack([gal[i] for i in gids])
        scores = {}
        for m, cl in sets.items():
            cl = [c for c in cl if c in orig and c in ident]
            if not cl:
                continue
            pid = np.array([ident[c] for c in cl])
            A = [sampled(emb[m][c], model) for c in cl]
            O = [sampled(orig[c], model) for c in cl]
            t1 = np.stack([a.mean(0) for a in A]) @ np.stack([o.mean(0) for o in O]).T
            allO = np.concatenate([orig[c][model] for c in cl])
            starts = np.cumsum([0] + [len(orig[c][model]) for c in cl[:-1]])
            t2 = np.stack([np.maximum.reduceat((emb[m][c][model] @ allO.T).max(0), starts) for c in cl])
            t3 = np.stack([unit(a.mean(0)) for a in A]) @ GM.T
            scores[m] = {"clips": cl, "pid": pid, "T1": (t1, pid), "T2": (t2, pid), "T3a": (t3, gids)}
        for att in ("T1", "T2", "T3a"):
            say(f"\n== privacy {att}, attacker {model}  (EER; T2 = worst frame, T3a = gallery from another session)")
            say(f"{'method':14s} {'n':>4s} {'EER':>6s} {'95% CI':>15s} {'frontal':>8s} {'profile':>8s} {'extreme':>8s}"
                f" {'rank-1':>7s}   ours minus this [95% CI]")
            boots = {}
            for m, s in scores.items():
                S, col = s[att]
                pid = s["pid"]
                same = pid[:, None] == col[None, :]
                val = eer(S[same], S[~same])
                strata = []
                for b in ("frontal", "profile", "extreme"):
                    rows = np.array([yawbin.get(c) == b for c in s["clips"]])
                    strata.append(f"{eer(S[rows][same[rows]], S[rows][~same[rows]]):.3f}" if rows.sum() >= 10
                                  else f"n={int(rows.sum())}")
                r1 = float((col[np.argmax(S, 1)] == pid).mean()) if att == "T3a" else None
                ids = sorted(set(pid))
                rows_of = {i: np.where(pid == i)[0] for i in ids}
                cols_of = {i: np.where(col == i)[0] for i in ids}
                rng = np.random.default_rng(0)          # same draws for every method on the same identities
                bs = []
                for _ in range(BOOT):
                    d = rng.choice(len(ids), len(ids))
                    r = np.concatenate([rows_of[ids[k]] for k in d])
                    q = np.concatenate([cols_of[ids[k]] for k in d])
                    sm = S[np.ix_(r, q)]
                    eq = pid[r][:, None] == col[q][None, :]
                    bs.append(eer(sm[eq], sm[~eq]))
                boots[m] = (val, np.array(bs), s["clips"])
                lo, hi = np.percentile(bs, [2.5, 97.5])
                results[f"privacy/{att}/{model}/{m}"] = {"eer": val, "ci": [lo, hi], "n": len(pid), "rank1": r1,
                                                        "strata": strata}
                s["row"] = (f"{m + ('*' if m in partial else ''):14s} {len(pid):4d} {val:6.3f} [{lo:.3f},{hi:.3f}] "
                            f"{strata[0]:>8s} {strata[1]:>8s} {strata[2]:>8s} {'' if r1 is None else f'{r1:.3f}':>7s}")
            for m, s in scores.items():
                extra = ""
                if m not in ("ours", "original") and "ours" in boots and boots["ours"][2] == boots[m][2]:
                    d = boots["ours"][1] - boots[m][1]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    extra = f"   {boots['ours'][0] - boots[m][0]:+.3f} [{lo:+.3f},{hi:+.3f}]"
                say(s["row"] + extra)


def boot_mean(values, groups, seed=0):
    ids = sorted(set(groups))
    of = {i: values[groups == i] for i in ids}
    sums, ns = np.array([of[i].sum() for i in ids]), np.array([len(of[i]) for i in ids])
    d = np.random.default_rng(seed).integers(0, len(ids), (BOOT, len(ids)))
    return np.percentile(sums[d].sum(1) / ns[d].sum(1), [2.5, 97.5])


def table(title, data, cols, ident, note=""):
    """data: method -> clip -> {column: number}. Prints means, and ours-minus-method for the first column."""
    if not data:
        return say(f"\n== {title}: no results yet")
    sets, partial = pick(data)
    say(f"\n== {title}{note}")
    say(f"{'method':14s} {'n':>4s} " + " ".join(f"{h:>12s}" for _, h in cols) + f"   ours minus this, {cols[0][1]} [95% CI]")
    for m, cl in sets.items():
        if not cl:
            continue
        vals = []
        for k, _ in cols:
            v = [data[m][c][k] for c in cl if data[m][c].get(k) is not None]
            vals.append(float(np.mean(v)) if v else float("nan"))
        extra = ""
        if m != "ours" and "ours" in sets and sets["ours"] == cl:
            k = cols[0][0]
            both = [c for c in cl if data[m][c].get(k) is not None and data["ours"][c].get(k) is not None]
            if both:
                d = np.array([data["ours"][c][k] - data[m][c][k] for c in both])
                lo, hi = boot_mean(d, np.array([ident.get(c, c) for c in both]))
                extra = f"   {d.mean():+.4f} [{lo:+.4f},{hi:+.4f}]"
        results[f"{title}/{m}"] = dict(zip([h for _, h in cols], vals), n=len(cl))
        say(f"{m + ('*' if m in partial else ''):14s} {len(cl):4d} " + " ".join(f"{v:12.4f}" for v in vals) + extra)


def consistency(emb, ident):
    for model, _ in MODELS:
        data = {}
        for m, d in emb.items():
            if m in NO_IDENTITY:
                continue
            rows = {}
            for c, r in d.items():
                E, idx = r[model], r["idx"]
                n = len(E)
                if n < 2:
                    continue
                s = E.sum(0)
                sim = E @ unit(s)
                adj = np.diff(idx) == 1
                rows[c] = {"all_pairs": float((s @ s - n) / (n * (n - 1))),
                           "next_frame": float((E[1:] * E[:-1]).sum(1)[adj].mean()) if adj.any() else None,
                           "worst_frame": float(sim.min()), "p5_frame": float(np.percentile(sim, 5))}
            if rows:
                data[m] = rows
        table(f"identity consistency ({model})", data,
              [("all_pairs", "all pairs"), ("next_frame", "next frame"), ("p5_frame", "5th pctile"),
               ("worst_frame", "worst frame")], ident,
              "  (cosine similarity between frames of one output video; 1 = the same face throughout)")


def main():
    ident = {r["clip"]: r["id"] for r in csv.DictReader(open(C.V / "v3_selection.csv"))}
    pe = load_json_dir("posexpr")
    yawbin = {}
    for d in pe.values():
        for c, r in d.items():
            y = r["orig_abs_yaw"]
            yawbin[c] = "frontal" if y < 30 else "profile" if y <= 60 else "extreme"
    say("head angle of the listed clips: " + ", ".join(
        f"{b} {sum(v == b for v in yawbin.values())}" for b in ("frontal", "profile", "extreme")))
    emb = load_embeddings()
    if emb:
        privacy(emb, ident, yawbin)
        consistency(emb, ident)
    for r in (x for d in pe.values() for x in d.values()):
        r["pose_mae"] = (r["yaw_err"] + r["pitch_err"] + r["roll_err"]) / 3
    cols = [("pose_mae", "pose MAE"), ("yaw_err", "yaw"), ("pitch_err", "pitch"), ("roll_err", "roll"),
            ("expr_err", "expression")]
    table("pose and expression error", pe, cols, ident, "  (lower is better)")
    for b in ("frontal", "profile", "extreme"):
        sub = {m: {c: r for c, r in d.items() if yawbin.get(c) == b} for m, d in pe.items()}
        if any(sub.values()):
            keys = [c for c in C.clips() if yawbin.get(c) == b]
            full = [m for m in sub if len(sub[m]) >= float(__import__("os").environ.get("MIN_SHARE", "0.9")) * len(keys)]
            common = [c for c in keys if all(c in sub[m] for m in full)]
            say(f"\n   head angle: {b} (n={len(common)})   pose MAE   expression")
            for m in full:
                v = [sub[m][c] for c in common]
                x = [r["expr_err"] for r in v if r["expr_err"] is not None]
                if v:
                    say(f"   {m:14s} {np.mean([r['pose_mae'] for r in v]):18.3f} {np.mean(x) if x else np.nan:12.4f}")
    table("Q-Align", load_json_dir("qalign"), [("quality", "quality"), ("aesthetics", "aesthetics")], ident,
          "  (higher is better; 'original' is the GT column)")
    vb = load_json_dir("vbench")
    table("VBench", vb, [("subject_consistency", "subject"), ("background_consistency", "background"),
                         ("motion_smoothness", "smoothness"), ("dino_step", "DINO step")], ident,
          "  (official VBench code; higher is better except the DINO step)")
    if "original" in vb:
        sets, partial = pick(vb)
        say("\n== Delta-GT = |mean DINO step of the method - that of the originals, same clips|  (lower is better)")
        for m, cl in sets.items():
            cl = [c for c in cl if c in vb["original"]]
            if m != "original" and cl:
                d = abs(np.mean([vb[m][c]["dino_step"] for c in cl]) - np.mean([vb["original"][c]["dino_step"] for c in cl]))
                results[f"delta_gt/{m}"] = float(d)
                say(f"{m + ('*' if m in partial else ''):14s} {d:.4f}   (n={len(cl)})")
    C.T.mkdir(parents=True, exist_ok=True)
    (C.T / "report.txt").write_text("\n".join(lines) + "\n")
    (C.T / "report.json").write_text(json.dumps(results, indent=1, default=float))
    say(f"\nsaved {C.T / 'report.txt'} and report.json")


if __name__ == "__main__":
    main()
