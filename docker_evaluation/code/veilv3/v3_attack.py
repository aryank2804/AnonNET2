#!/usr/bin/env python3
import argparse, csv, json
import numpy as np


def vec(rec):
    E = np.asarray(rec["embeddings"], dtype=np.float32)
    if len(E) == 0:
        return None
    v = E.mean(0)
    return v / np.linalg.norm(v)


def eer_tar(gen, imp):
    g, i = np.sort(gen), np.sort(imp)
    th = np.concatenate([g, i]); th.sort()
    fnmr = np.searchsorted(g, th, side="left") / len(g)
    fmr = 1 - np.searchsorted(i, th, side="left") / len(i)
    k = np.argmin(np.abs(fnmr - fmr))
    eer = (fnmr[k] + fmr[k]) / 2
    t = np.quantile(i, 0.99)
    tar = float((g >= t).mean())
    return float(eer), tar


def metrics(S, pid, gid, rows=None, cols=None):
    rows = np.arange(len(pid)) if rows is None else rows
    cols = np.arange(len(gid)) if cols is None else cols
    Ss = S[np.ix_(rows, cols)]
    p, g = pid[rows], gid[cols]
    order = np.argsort(-Ss, axis=1)
    top = g[order]
    r1 = float((top[:, 0] == p).mean())
    r5 = float((top[:, :5] == p[:, None]).any(1).mean())
    same = (p[:, None] == g[None, :])
    eer, tar = eer_tar(Ss[same], Ss[~same])
    return dict(rank1=r1, rank5=r5, eer=eer, tar_far1=tar, n_probes=int(len(rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out")
    a = ap.parse_args()

    lab = {r["id"]: r for r in csv.DictReader(open(a.labels))}
    sel = list(csv.DictReader(open(a.sel)))
    yaw = {}
    if a.manifest:
        m = json.load(open(a.manifest)); cl = m.get("clips", m)
        it = cl.items() if isinstance(cl, dict) else ((c.get("clip_id"), c) for c in cl)
        yaw = {k: v.get("yaw_bin") for k, v in it if isinstance(v, dict)}
    G = json.load(open(a.gallery)); P = json.load(open(a.probe))

    gal, pro, miss_g, miss_p = {}, [], 0, 0
    for r in sel:
        if r["role"] == "gallery":
            v = vec(G[r["clip"]]) if r["clip"] in G else None
            if v is None: miss_g += 1
            else: gal[r["id"]] = v
    for r in sel:
        if r["role"] == "probe":
            v = vec(P[r["clip"]]) if r["clip"] in P else None
            if v is None: miss_p += 1; continue
            pro.append((r, v))
    ids = sorted(gal)
    gid = np.array(ids); GM = np.stack([gal[i] for i in ids])
    pid = np.array([r["id"] for r, _ in pro]); PM = np.stack([v for _, v in pro])
    keep = np.isin(pid, gid); pid, PM = pid[keep], PM[keep]; pro = [x for x, k in zip(pro, keep) if k]
    S = PM @ GM.T
    print(f"gallery ids {len(ids)} (no-face galleries dropped: {miss_g}); probes {len(pid)} (no-face probes dropped: {miss_p})")

    out = {"n_gallery": len(ids), "n_probes": int(len(pid)), "missing_gallery": miss_g, "missing_probe": miss_p}
    out["overall"] = metrics(S, pid, gid)

    rng = np.random.default_rng(0)
    rows_of = {i: np.where(pid == i)[0] for i in ids}
    colidx = {i: k for k, i in enumerate(ids)}
    bs = {"rank1": [], "eer": []}
    for _ in range(a.boot):
        s = rng.choice(ids, len(ids), replace=True)
        rows = np.concatenate([rows_of[i] for i in s]); cols = np.array([colidx[i] for i in s])
        m = metrics(S, pid, gid, rows, cols)
        bs["rank1"].append(m["rank1"]); bs["eer"].append(m["eer"])
    out["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in bs.items()}

    sh = []
    for _ in range(20):
        perm = rng.permutation(len(gid))
        sh.append(float((gid[perm][np.argsort(-S, axis=1)[:, 0]] == pid).mean()))
    out["shuffle_control_rank1"] = float(np.mean(sh))

    def sub(name, fn):
        d = {}
        for val in sorted({fn(r) for r, _ in pro}, key=str):
            rows = np.array([k for k, (r, _) in enumerate(pro) if fn(r) == val])
            if len(rows) >= 20:
                d[str(val)] = metrics(S, pid, gid, rows=rows)
        out[name] = d
    sub("by_gender", lambda r: lab[r["id"]]["gender"])
    sub("by_race_group", lambda r: lab[r["id"]]["race_group"])
    if yaw:
        sub("by_probe_yaw_bin", lambda r: yaw.get(r["clip"]))
    sub("by_probe_pose_proxy", lambda r: r["pose"])

    o = out["overall"]
    print(f"\nOVERALL  rank-1 {o['rank1']:.3f} [{out['ci95']['rank1'][0]:.3f},{out['ci95']['rank1'][1]:.3f}]  "
          f"rank-5 {o['rank5']:.3f}  EER {o['eer']:.3f} [{out['ci95']['eer'][0]:.3f},{out['ci95']['eer'][1]:.3f}]  "
          f"TAR@FAR1% {o['tar_far1']:.3f}   (chance rank-1 {1/len(ids):.4f}; label-shuffle control {out['shuffle_control_rank1']:.4f})")
    for k in ("by_gender", "by_race_group", "by_probe_yaw_bin", "by_probe_pose_proxy"):
        if k in out:
            print(f"\n{k}")
            for v, m in out[k].items():
                print(f"  {v:14s} n={m['n_probes']:3d}  rank-1 {m['rank1']:.3f}  EER {m['eer']:.3f}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
        print("\nsaved", a.out)


if __name__ == "__main__":
    main()
