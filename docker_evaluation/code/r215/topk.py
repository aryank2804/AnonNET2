#!/usr/bin/env python3
"""R2.15: top-k identification (rank-1, 5, 10, 20 and the full CMC curve) from embeddings that are already saved.
CPU, numpy only, about a minute. Reads only; writes $R/anon2v3/topk/{summary.txt,cmc.csv}.

  256       probes: $R/tbiom/raw/embed/<method>/<clip>.npz, frames 0/20/40/60/80 averaged (exactly as report.py T3a)
            gallery: $R/veilv3/emb_v3/<model>_original.json, clips with role 'gallery' in v3_selection.csv
  mead/side probes and gallery: $R/anon2v3/privacy/scores/<set>/<model>_<method>.json (exactly as score_sets.sh)

Closed-set identification: each probe is ranked against every gallery identity; rank-k = share of probes whose
true identity is among the k best matches. LOWER = more private. Chance rank-k = k / gallery size.
Every method is scored on the clips that all methods of that set have; ours and the original are always kept
(so on side the table uses the clips ours did not refuse), other methods under 90% of clips are left out and named.
95% ranges: bootstrap over people (gallery and probes resampled together, the same draws for every method),
as in v3_attack.py. Check: the 256 rank-1 must equal the T3a rank-1 column of tbiom/report.txt,
and the mead/side rank-1 that of anon2v3/privacy/scores/summary.txt.
  python topk.py                 (all three sets)
  python topk.py 256 mead        (some)"""
import csv, json, os, sys
from pathlib import Path
import numpy as np

R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
W, V, T = R / "anon2v3", R / "veilv3", R / "tbiom"
OUT = W / "topk"
KS = (1, 5, 10, 20)
BOOT = int(os.environ.get("BOOT", "1000"))
SAMPLED = [0, 20, 40, 60, 80]
M256 = ["original", "ours", "anonnet", "inswapper", "deepprivacy2", "ciagan", "ablA", "blur", "pixelation", "falco"]
MSET = ["original", "swaps", "anonnet", "inswapper", "deepprivacy2", "ciagan", "blur", "pixelation"]
SETDIR = {"mead": "veilmead", "side": "veilside"}
MODELS = [("adaface", "adaface", "adaface"), ("magface", "magface", "magface_bgr")]   # (shown, npz key, json name)


def unit(v):
    return v / np.linalg.norm(v)


def jvec(rec):
    if not rec or not rec.get("embeddings"):
        return None
    return unit(np.asarray(rec["embeddings"], np.float32).mean(0))


def load_256(key, gname):
    sel = list(csv.DictReader(open(V / "v3_selection.csv")))
    wanted = set((V / "run256.txt").read_text().split())
    G = json.loads((V / "emb_v3" / f"{gname}_original.json").read_text())
    gal = {r["id"]: jvec(G.get(r["clip"])) for r in sel if r["role"] == "gallery"}
    gal = {i: v for i, v in gal.items() if v is not None}
    owner = {r["clip"]: r["id"] for r in sel if r["role"] == "probe" and r["clip"] in wanted}
    probes = {}
    for m in M256:
        d, got = T / "raw/embed" / m, {}
        if d.is_dir():
            for c in owner:
                p = d / f"{c}.npz"
                if p.exists():
                    z = np.load(p)
                    keep = np.isin(z["idx"], SAMPLED)
                    if keep.any():
                        got[c] = unit(z[key][keep].mean(0))
        if got:
            probes[m] = got
    return gal, owner, probes


def load_set(s, gname):
    sel = list(csv.DictReader(open(R / SETDIR[s] / "selection.csv")))
    d = W / "privacy/scores" / s
    G = json.loads((d / f"{gname}_original.json").read_text())
    gal = {r["id"]: jvec(G.get(r["clip"])) for r in sel if r.get("role", "probe") == "gallery"}
    gal = {i: v for i, v in gal.items() if v is not None}
    owner = {r["clip"]: r["id"] for r in sel if r.get("role", "probe") == "probe"}
    probes = {}
    for m in MSET:
        p = d / f"{gname}_{m}.json"
        if p.exists():
            P = json.loads(p.read_text())
            got = {c: jvec(P.get(c)) for c in owner}
            got = {c: v for c, v in got.items() if v is not None}
            if got:
                probes["ours" if m == "swaps" else m] = got
    return gal, owner, probes


def ranks(S, true_col, rows, cols):
    """Rank of the true identity for each probe row (1 = best), against the gallery columns `cols`."""
    sub = S[np.ix_(rows, cols)]
    t = S[rows, true_col[rows]][:, None]
    return (sub > t).sum(1) + 1


def run(name, gal, owner, probes, lines, cmc_rows):
    ids = sorted(gal)
    col = {i: k for k, i in enumerate(ids)}
    GM = np.stack([gal[i] for i in ids])
    need = 0.9 * max(len(p) for p in probes.values())
    keep = [m for m in probes if len(probes[m]) >= need or m in ("ours", "original")]   # ours is never dropped
    out = [m for m in probes if m not in keep]
    common = sorted(c for c in owner if owner[c] in col and all(c in probes[m] for m in keep))
    pid = np.array([col[owner[c]] for c in common])
    rows_of = [np.where(pid == k)[0] for k in range(len(ids))]
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(BOOT):
        g = rng.integers(0, len(ids), len(ids))
        draws.append((np.concatenate([rows_of[k] for k in g]).astype(int), g))
    allrows, allcols = np.arange(len(common)), np.arange(len(ids))
    res = {}
    for m in keep:
        S = np.stack([probes[m][c] for c in common]) @ GM.T
        rk = ranks(S, pid, allrows, allcols)
        bs = []
        for r, g in draws:
            if len(r) == 0:
                continue
            # pid indexes the full gallery; inside a draw the true column must be one of the drawn ones (it is,
            # because rows are drawn per drawn identity), so compare against the drawn columns
            sub = S[np.ix_(r, g)]
            t = S[r, pid[r]][:, None]
            rr = (sub > t).sum(1) + 1
            bs.append([(rr <= k).mean() for k in KS])
        res[m] = (np.array([(rk <= k).mean() for k in KS]), np.array(bs), rk)
        for k in range(1, len(ids) + 1):
            cmc_rows.append([name.split()[0], name.split()[1], m, k, f"{(rk <= k).mean():.4f}"])
    lines.append(f"\n== {name}: {len(common)} probe clips that every method has, {len(set(pid))} people, "
                 f"gallery {len(ids)} identities (chance: " + ", ".join(f"rank-{k} {min(1, k / len(ids)):.3f}" for k in KS) + ")")
    if out:
        lines.append("   left out (under 90% of clips): " + ", ".join(f"{m} ({len(probes[m])})" for m in out))
    lines.append(f"{'method':14s}" + "".join(f"{'rank-' + str(k):>22s}" for k in KS))
    for m, (v, bs, _) in res.items():
        lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
        lines.append(f"{m:14s}" + "".join(f"   {v[j]:.3f} [{lo[j]:.3f},{hi[j]:.3f}]" for j in range(len(KS))))
    if "ours" in res:
        lines.append("ours minus this (negative = ours more private; a range that includes 0 = no proven difference)")
        for m, (v, bs, _) in res.items():
            if m in ("ours", "original"):
                continue
            d = res["ours"][1] - bs
            lo, hi = np.percentile(d, 2.5, 0), np.percentile(d, 97.5, 0)
            dv = res["ours"][0] - v
            lines.append(f"  vs {m:12s}" + "".join(f"  {dv[j]:+.3f} [{lo[j]:+.3f},{hi[j]:+.3f}]" for j in range(len(KS))))


def main():
    sets = sys.argv[1:] or ["256", "mead", "side"]
    OUT.mkdir(parents=True, exist_ok=True)
    lines, cmc_rows = [f"Top-k closed-set identification (R2.15). Lower = more private. Bootstrap {BOOT} draws over people."], []
    for s in sets:
        for shown, key, gname in MODELS:
            try:
                gal, owner, probes = load_256(key, gname) if s == "256" else load_set(s, gname)
            except FileNotFoundError as e:
                lines.append(f"\n== {s} {shown}: missing input {e.filename}, skipped")
                continue
            if not probes:
                lines.append(f"\n== {s} {shown}: no probe embeddings found, skipped")
                continue
            run(f"{s} {shown}", gal, owner, probes, lines, cmc_rows)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    with open(OUT / "cmc.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["set", "attacker", "method", "k", "identification_rate"]); w.writerows(cmc_rows)
    print("\n".join(lines))
    print(f"\nsaved {OUT / 'summary.txt'} and {OUT / 'cmc.csv'}")


if __name__ == "__main__":
    main()
