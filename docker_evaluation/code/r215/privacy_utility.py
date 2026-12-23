#!/usr/bin/env python3
"""R2.22: privacy-utility plots for the 256, built only from result files already on the cluster. CPU, seconds.
Privacy (y): T1 EER from $R/tbiom/report.json (higher = more private, 0.5 = chance), with its 95% range.
Utility (x), one panel each:
  face-crop Q-Align quality   $R/anon2v3/qalign_face/summary.txt      (higher = better, with 95% range)
  head-pose error             $R/tbiom/report.json                    (degrees, lower = better)
  mouth follows original      $R/anon2v3/quality_fast/summary.txt     (1 = same movement as the original)
  SSIM outside the face       $R/anon2v3/ssim_outside/summary.txt     (1 = background unchanged)
Writes $R/anon2v3/privacy_utility/privacy_utility_<attacker>.{pdf,png} and points.csv (every plotted number and its file).
  python privacy_utility.py"""
import csv, json, os, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(os.environ.get("R", "/srv/storage/stars@storage3.sophia.grid5000.fr/akhurana"))
W, T = R / "anon2v3", R / "tbiom"
OUT = W / "privacy_utility"
SHOW = {"original": "Original", "ours": "AnonNET2 (ours)", "anonnet": "AnonNET", "inswapper": "Inswapper",
        "deepprivacy2": "DeepPrivacy2", "ciagan": "CIAGAN", "ablA": "Ablation A", "blur": "Blur", "pixelation": "Pixelation"}
ALIAS = {"anonnet": "anonnet", "anonnet_videos": "anonnet", "swaps": "ours", "ours": "ours", "inswapper": "inswapper",
         "inswapper_256": "inswapper", "deepprivacy2": "deepprivacy2", "deepprivacy2_256": "deepprivacy2",
         "ciagan": "ciagan", "ciagan_256": "ciagan", "ablation a": "ablA", "abla": "ablA", "abla_256": "ablA",
         "blur": "blur", "blur_256": "blur", "pixelation": "pixelation", "pixelation_256": "pixelation", "original": "original"}
NUM = r"(-?\d+\.\d+)"
OURS, OTHER, TEXT, MUTED = "#257de0", "#666666", "#191919", "#666666"


def key(name):
    return ALIAS.get(name.strip().lower())


def qalign_face(path):
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^(\S+)\s+" + NUM + r" \[" + NUM + "," + NUM + r"\]", line)
        if m and key(m.group(1)) and key(m.group(1)) not in out:
            out[key(m.group(1))] = tuple(float(x) for x in m.groups()[1:])
    return out


def ssim_face(path):
    out = {}
    for line in path.read_text().splitlines():
        if line.startswith("head masked"):
            break
        m = re.match(r"^(\S.*?)\s{2,}" + NUM + r" \[" + NUM + r", " + NUM + r"\]", line)
        if m and key(m.group(1)):
            out[key(m.group(1))] = tuple(float(x) for x in m.groups()[1:])
    out.setdefault("original", (1.0, 1.0, 1.0))
    return out


def mouth(path):
    lines = path.read_text().splitlines()
    head = next(l for l in lines if "swaps" in l).split()
    row = next(l for l in lines if l.startswith("mouth follows original")).split()[3:]
    return {key(h): (float(v), None, None) for h, v in zip(head, row) if key(h)}


def place_labels(fig, ax, pts):
    """Put each name next to its point, avoiding other names, points and error bars; a thin leader line if it moves away."""
    ax.set_ylim(0, 0.55)
    ax.margins(x=0.12)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    box = ax.get_window_extent(r)
    from matplotlib.transforms import Bbox
    obst = []
    for m, x, y, ylo, yhi in pts:
        (px, py0), (_, py1) = ax.transData.transform((x, ylo)), ax.transData.transform((x, yhi))
        obst.append((m, Bbox([[px - 6, min(py0, py1)], [px + 6, max(py0, py1)]])))
    taken, cands = [], []
    for d in (7, 16, 28):
        cands += [(d, d * .45, "left", "bottom"), (d, -d * .45, "left", "top"), (-d, d * .45, "right", "bottom"),
                  (-d, -d * .45, "right", "top"), (d, 0, "left", "center"), (-d, 0, "right", "center")]
    for m, x, y, _, _ in sorted(pts, key=lambda p: p[0] != "ours"):
        best = None
        for n, (dx, dy, ha, va) in enumerate(cands):
            a = ax.annotate(SHOW[m], (x, y), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va,
                            fontsize=7.5, color=TEXT, fontweight="bold" if m == "ours" else "normal",
                            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5, shrinkA=0, shrinkB=4) if n >= 6 else None)
            bb = a.get_window_extent(r).expanded(1.04, 1.1)
            hit = sum(bb.overlaps(o) for o in taken) + sum(bb.overlaps(b) for o, b in obst)
            inside = box.contains(bb.x0, bb.y0) and box.contains(bb.x1, bb.y1)
            score = hit * 100 + (0 if inside else 50) + n
            if best is None or score < best[0]:
                if best:
                    best[1].remove()
                best = (score, a, bb)
            else:
                a.remove()
            if hit == 0 and inside:
                break
        taken.append(best[2])


def main():
    rep = json.loads((T / "report.json").read_text())
    pose = {m: (v["pose MAE"], None, None) for k, v in rep.items() if k.startswith("pose and expression error/")
            for m in [k.split("/")[1]] if m in SHOW}
    pose["original"] = (0.0, None, None)
    panels = [("Face-crop Q-Align quality (higher = better)", qalign_face(W / "qalign_face/summary.txt"), "anon2v3/qalign_face/summary.txt"),
              ("Head-pose error, degrees (lower = better)", pose, "tbiom/report.json"),
              ("Mouth follows original (1 = same movement)", mouth(W / "quality_fast/summary.txt"), "anon2v3/quality_fast/summary.txt"),
              ("SSIM outside the face (1 = unchanged)", ssim_face(W / "ssim_outside/summary.txt"), "anon2v3/ssim_outside/summary.txt")]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for att in ("adaface", "magface"):
        priv = {k.split("/")[3]: v for k, v in rep.items() if k.startswith(f"privacy/T1/{att}/")}
        fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5))
        for ax, (title, util, src) in zip(axes.flat, panels):
            pts = []
            for m in SHOW:
                if m not in priv or m not in util:
                    continue
                x, xlo, xhi = util[m]
                y, (ylo, yhi) = priv[m]["eer"], priv[m]["ci"]
                c = OURS if m == "ours" else OTHER
                ax.errorbar(x, y, yerr=[[y - ylo], [yhi - y]],
                            xerr=None if xlo is None else [[x - xlo], [xhi - x]],
                            fmt="o", ms=6 if m != "ours" else 8, color=c, ecolor=c, elinewidth=1, capsize=0,
                            mfc="white" if m == "original" else c, mec=c, zorder=3 if m == "ours" else 2)
                pts.append((m, x, y, ylo, yhi))
                rows.append([att, title, m, x, xlo, xhi, y, ylo, yhi, src, "tbiom/report.json"])
            if "pose" in title:
                ax.invert_xaxis()        # better utility to the right in every panel
            place_labels(fig, ax, pts)
            ax.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
            ax.set_xlabel(title, fontsize=9, color=TEXT)
            ax.set_ylabel(f"Privacy: T1 EER, {'AdaFace' if att == 'adaface' else 'MagFace'}", fontsize=9, color=TEXT)
            ax.set_ylim(0, 0.55)
            ax.tick_params(labelsize=8, colors=MUTED)
            ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#bbbbbb")
        fig.suptitle("Privacy against utility, main set (254 clips). Up = more private (dashed: chance), right = more useful.",
                     fontsize=10, color=TEXT)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"privacy_utility_{att}.{ext}", dpi=200)
        plt.close(fig)
    with open(OUT / "points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attacker", "panel", "method", "x", "x_lo", "x_hi", "eer", "eer_lo", "eer_hi", "x_source", "eer_source"])
        w.writerows(rows)
    print(f"saved {OUT}/privacy_utility_adaface.pdf/.png, privacy_utility_magface.pdf/.png and points.csv")


if __name__ == "__main__":
    main()
