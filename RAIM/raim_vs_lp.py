"""RAIM against the McCormick LP (+-1 deg), camera by camera -> figures/raim_vs_lp.png and numbers on screen.
Use of the bound = |true - COLMAP| / (distance from COLMAP to the edge of the set on that side), largest over the axes of a
camera's centre (3) or rotation (3). At most 1: the true value is inside. The same formula for every method. GT: evaluation only."""
import json, subprocess, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H)
git = lambda p: json.loads(subprocess.run(["git", "-C", ROOT, "show", "origin/main:" + p], capture_output=True, check=True).stdout)
LP = {"LEGO": json.load(open(ROOT + "/lego_work/out_lego_spiral30/mccormick/rot1_depth50.json")),
      "Chair": git("chair/chair_spiral30/set_results/mccormick_joint/rot1_depth50.json")}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COL = {"RAIM (paper)": "#a9a8a2", "RAIM (joint)": "#eb6834", "McCormick LP ±1°": "#2a78d6"}
MK = {"RAIM (paper)": "s", "RAIM (joint)": "X", "McCormick LP ±1°": "o"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})


def use(d, lo, hi):                                          # d = true - COLMAP; lo <= 0 <= hi relative to COLMAP
    d, lo, hi = map(np.asarray, (d, lo, hi)); k = hi - lo > 1e-12
    return float(np.max(np.where(d >= 0, d / np.where(hi > 0, hi, np.inf), d / np.where(lo < 0, lo, -np.inf))[k]))


D = {}
for n in LP:
    s = n.lower(); J = {m: json.load(open(H + "/results/%s_%s_relaxed.json" % (s, m))) for m in ("pnp", "joint")}; u = J["joint"]["scene_unit"]
    for lab, m in (("RAIM (paper)", "pnp"), ("RAIM (joint)", "joint")):
        D[n, lab] = {c: (use(v["err"][:3], -np.array(v["pl"][:3]), v["pl"][:3]), use(v["err"][3:], -np.array(v["pl"][3:]), v["pl"][3:]), 2 * u * max(v["pl"][:3])) for c, v in J[m]["cameras"].items()}
    D[n, "McCormick LP ±1°"] = {c: (use(np.subtract(v["gt"], v["colmap"]), np.subtract(v["lo"], v["colmap"]), np.subtract(v["hi"], v["colmap"])),
                                              use(v["gt_rot_deg"], v["rot_lo_deg"], v["rot_hi_deg"]), u * max(np.subtract(v["hi"], v["lo"]))) for c, v in LP[n]["cameras"].items()}
num = lambda c: int(c.split(".")[0])
fig, axs = plt.subplots(2, 3, figsize=(13, 6.2), sharex=True)
for r, n in enumerate(LP):
    for lab in COL:
        X = D[n, lab]; c = sorted(X, key=num); V = np.array([X[k] for k in c])
        print("%-6s %-20s centre: misses %2d, median use %.2f, worst %.2f (%s) | rotation: misses %2d, median %.2f, worst %.2f (%s) | either missed %d | width median %.3f (%.3f-%.3f)" % (
            n, lab, (V[:, 0] > 1).sum(), np.median(V[:, 0]), V[:, 0].max(), c[V[:, 0].argmax()], (V[:, 1] > 1).sum(), np.median(V[:, 1]), V[:, 1].max(), c[V[:, 1].argmax()],
            (V[:, :2].max(1) > 1).sum(), np.median(V[:, 2]), V[:, 2].min(), V[:, 2].max()))
        for q in range(3):
            axs[r, q].plot([num(k) for k in c], V[:, q], marker=MK[lab], ms=5, lw=.8, color=COL[lab], mec="none", label=lab)
    for q, t in enumerate(("centre: use of the bound", "rotation: use of the bound", "width of the centre box (scene units)")):
        ax = axs[r, q]; ax.set_yscale("log"); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_title("%s, %s" % (n, t), loc="left", fontsize=10.5, color=INK)
        if q < 2:
            top = ax.get_ylim()[1] * 1.3; ax.axhspan(1, top, color="#eb6834", alpha=.08, lw=0); ax.axhline(1, color=INK, lw=1); ax.set_ylim(top=top)
        if r == 1:
            ax.set_xlabel("camera (spiral order)")
from matplotlib.patches import Patch
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h + [Patch(facecolor="#eb6834", alpha=.15)], l + ["shaded: true value outside the set (miss)"], loc="lower center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(H + "/figures/raim_vs_lp.png", dpi=200)
