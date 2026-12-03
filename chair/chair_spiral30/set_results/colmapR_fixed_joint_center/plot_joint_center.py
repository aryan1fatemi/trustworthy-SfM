"""Volumes and 2D views of the joint center regions in joint_center.json (run joint_center.py first).
P_out = intersection of the half-spaces d . c <= h(d)   (contains the true joint region)
P_in  = convex hull of the LP maximisers c_d             (inside the true joint region)
box   = product of the per-axis ranges (the axis directions +-x, +-y, +-z)
Writes joint_center_summary.txt and joint_center_regions.png (each panel: orthogonal projection onto two axes, relative to GT)."""
import os, json, numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, Delaunay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(HERE, "joint_center.json")))
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})
lines, res = [], {}
for cam, r in J.items():
    D, h, P = np.array(r["dirs"]), np.array(r["h"]), np.array(r["argmax"])
    gt, cm = np.array(r["gt"]), np.array(r["colmap"])
    inner = ConvexHull(P)
    hs = HalfspaceIntersection(np.hstack([D, -h[:, None]]), P.mean(0))
    outer = ConvexHull(hs.intersections)
    lo = np.array([-h[np.argmax(D @ -e)] for e in np.eye(3)]); hi = np.array([h[np.argmax(D @ e)] for e in np.eye(3)])
    vbox = np.prod(hi - lo)
    gt_out = bool(np.all(D @ gt <= h + 1e-9))
    cm_in = bool(Delaunay(P).find_simplex(cm) >= 0)
    res[cam] = dict(P=P, V=hs.intersections, gt=gt, cm=cm, lo=lo, hi=hi)
    lines.append("%s  box widths %s;  volume: box %.2e, P_out %.2e (%.2f of box), P_in %.2e (%.2f of P_out);  "
                 "GT in P_out: %s;  COLMAP in P_in: %s;  %d directions"
                 % (cam, np.round(hi - lo, 3), vbox, outer.volume, outer.volume / vbox, inner.volume,
                    inner.volume / outer.volume, gt_out, cm_in, len(D)))
open(os.path.join(HERE, "joint_center_summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

pairs = [(0, 1), (0, 2), (1, 2)]
fig, axs = plt.subplots(len(res), 3, figsize=(10, 3.2 * len(res)))
for row, (cam, r) in zip(np.atleast_2d(axs), res.items()):
    for ax, (a, b) in zip(row, pairs):
        for pts, col, alpha in ((r["V"], BLUE, 0.3), (r["P"], ORANGE, 0.75)):
            q = pts[:, [a, b]] - r["gt"][[a, b]]
            hv = ConvexHull(q).vertices
            ax.add_patch(Polygon(q[hv], closed=True, facecolor=col, alpha=alpha, edgecolor=col, linewidth=1))
        ax.add_patch(Rectangle(r["lo"][[a, b]] - r["gt"][[a, b]], *(r["hi"] - r["lo"])[[a, b]], fill=False,
                               edgecolor=INK2, linestyle="--", linewidth=1))
        ax.plot(0, 0, "o", color=INK, ms=5, zorder=4)
        d = r["cm"][[a, b]] - r["gt"][[a, b]]
        ax.plot(d[0], d[1], "D", mfc=SURF, mec=INK, mew=1.2, ms=5, zorder=5)
        ax.set_xlabel("%s − GT" % "xyz"[a]); ax.set_ylabel("%s − GT" % "xyz"[b])
        ax.set_aspect("equal", adjustable="datalim"); ax.autoscale_view()
    row[0].set_title("camera %s" % cam, loc="left", color=INK, fontsize=10)
fig.legend([Line2D([], [], color=BLUE, lw=6, alpha=0.3), Line2D([], [], color=ORANGE, lw=6, alpha=0.75),
            Line2D([], [], color=INK2, ls="--"), Line2D([], [], marker="o", ls="", color=INK, ms=5),
            Line2D([], [], marker="D", ls="", mfc=SURF, mec=INK, mew=1.2, ms=5)],
           ["outer approximation P_out", "inner approximation P_in", "box of per-axis ranges", "ground truth", "COLMAP"],
           loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=5, frameon=False, fontsize=9)
fig.suptitle("Joint center region, rotations fixed at COLMAP's (projections onto axis pairs; scene units, camera 22's axes)",
             color=INK, y=0.995, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(HERE, "joint_center_regions.png"), dpi=200)
print("-> joint_center_regions.png")
