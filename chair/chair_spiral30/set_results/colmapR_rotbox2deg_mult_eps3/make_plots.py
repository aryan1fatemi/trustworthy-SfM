"""Plots for the joint set with unknown rotations (chair spiral, 30 cameras). Run from this folder:  python make_plots.py
Inputs (this folder): outer run (known_rotation.py --rot), inner-bound run (inner_bound.py).
  centre_width_hist.png        histogram over cameras of the centre range width, per axis: fixed-R, inner, outer
  centre_ranges_per_camera.png per camera and axis: outer and inner ranges and COLMAP's estimate, relative to the GT centre
  rotation_ranges.png          per camera and axis: outer rotation range and the true rotation error (deg)
Units: the LP works in a gauge (camera 22 at the origin, |x of camera 20| = 1). Lengths are converted to scene units
(NeRF world units; the cameras are 4.03 from the object) with S = 1.1698 scene units per gauge unit, the GT distance the
gauge fixes (|x of camera 20 - camera 22| in camera 22's frame, from transforms.json). Axes stay those of camera 22."""
import os, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
O = json.load(open(os.path.join(HERE, "chair_spiral30_COLMAP_results_exhaustive_known_rotation_30cams_rot.json")))
I = json.load(open(os.path.join(HERE, "inner_mult_eps3.json")))["ranges"]
S = 1.169788407255108                       # scene units per gauge unit (see the docstring)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})
cams = sorted(O["centre_ranges"], key=lambda s: int(s.split(".")[0]))           # spiral order 1..30 (22 = gauge)
num = [int(c.split(".")[0]) for c in cams]

# ---------------------------------------------------------------- 1. width histograms
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for a, ax in enumerate(axs):
    ax_ = "xyz"[a]
    w = {"fixed-R (COLMAP rotations)": [], "inner bound": [], "outer bound": []}
    for c in cams:
        if ax_ in I.get(c, {}):
            v = I[c][ax_]
            w["fixed-R (COLMAP rotations)"].append(S * v["fixed_R_width"])
            w["inner bound"].append(S * v["inner_width"])
            w["outer bound"].append(S * v["outer_width"])
    bins = np.linspace(0, max(max(x) for x in w.values()) * 1.02, 22)
    for (lab, x), col in zip(w.items(), (AQUA, ORANGE, BLUE)):
        ax.hist(x, bins=bins, color=col, alpha=0.75, label=lab, edgecolor=SURF, linewidth=1)
        ax.axvline(np.median(x), color=col, linewidth=2)
    ax.set_title("centre %s  (n = %d cameras)" % (ax_, len(x)), color=INK, fontsize=10, loc="left")
    ax.set_xlabel("range width (scene units)")
axs[0].set_ylabel("cameras")
axs[0].legend(frameon=False, fontsize=9)
fig.suptitle("Camera-centre range widths, rotations unknown within ±2°  (vertical lines: medians)",
             color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "centre_width_hist.png"), dpi=200)

# ---------------------------------------------------------------- 2. ranges per camera
fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
xs = np.arange(len(cams))
for a, ax in enumerate(axs):
    ax_ = "xyz"[a]
    for n_, c in zip(xs, cams):
        r = O["centre_ranges"][c]
        ref = r["gt"][a]
        ax.plot([n_, n_], [S * (r["lo"][a] - ref), S * (r["hi"][a] - ref)], color=BLUE, linewidth=6, alpha=0.35,
                solid_capstyle="butt")
        if ax_ in I.get(c, {}):
            il, ih = np.subtract(I[c][ax_]["inner"], ref)
            ax.plot([n_, n_], [S * il, S * ih], color=ORANGE, linewidth=3, solid_capstyle="butt")
        ax.plot(n_, S * (r["colmap"][a] - ref), "D", ms=4.5, mfc=SURF, mec=INK, mew=1.2, zorder=3)
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_ylabel("%s − GT (scene units)" % ax_)
axs[-1].set_xticks(xs); axs[-1].set_xticklabels(num, fontsize=8)
axs[-1].set_xlabel("camera (spiral order; 22 is the gauge origin, 20 fixes the scale on x)")
axs[0].legend([Line2D([], [], color=BLUE, lw=6, alpha=0.35), Line2D([], [], color=ORANGE, lw=3),
               Line2D([], [], marker="D", ls="", mfc=SURF, mec=INK, mew=1.2, ms=4.5), Line2D([], [], color=INK, lw=1)],
              ["outer bound (linearised LP)", "inner bound (feasible scenes found)", "COLMAP estimate", "ground truth (0)"],
              frameon=False, fontsize=9, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.suptitle("Camera-centre ranges per camera, relative to the true centre (scene units, camera 22's axes)",
             color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "centre_ranges_per_camera.png"), dpi=200)

# ---------------------------------------------------------------- 3. rotation ranges
R = O["rotation_ranges"]
rc = sorted(R, key=lambda s: int(s.split(".")[0]))
fig, axs = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True)
xs = np.arange(len(rc))
for a, ax in enumerate(axs):
    for n_, c in zip(xs, rc):
        ax.plot([n_, n_], [R[c]["lo_deg"][a], R[c]["hi_deg"][a]], color=BLUE, linewidth=6, alpha=0.35, solid_capstyle="butt")
        ax.plot(n_, R[c]["gt_deg"][a], "o", ms=4, color=INK, zorder=3)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_ylabel("δ%s (deg)" % "xyz"[a])
axs[-1].set_xticks(xs); axs[-1].set_xticklabels([c.split(".")[0] for c in rc], fontsize=8)
axs[-1].set_xlabel("camera (spiral order; 22 is the gauge, rotation fixed)")
axs[0].legend([Line2D([], [], color=BLUE, lw=6, alpha=0.35), Line2D([], [], marker="o", ls="", color=INK, ms=4)],
              ["outer rotation range (the assumed ±2° box; narrower only for δx of 21 and 23)",
               "true rotation error  R_true = R_COLMAP Exp(δ)"],
              frameon=False, fontsize=9, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.suptitle("Rotation ranges per camera (rotation vector δ relative to COLMAP)", color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "rotation_ranges.png"), dpi=200)
print("written: centre_width_hist.png, centre_ranges_per_camera.png, rotation_ranges.png")
