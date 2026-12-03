"""3D view of the camera-center sets of 5 cameras, rotations fixed at COLMAP's, windows max(3, 1.5 r).
  blue box     = product of the per-axis ranges [lo_x, hi_x] x [lo_y, hi_y] x [lo_z, hi_z]
  orange hull  = convex hull of the 42 LP maximisers: every center in it has a completion (other centers and all
                 points with every detection inside its window), since the set is convex at fixed rotations
Coordinates relative to the true center, scene units, camera 22's axes.
Inputs: joint_center.json (21, 13, 2), joint_center_7_28.json (7, 28).  Writes center_sets_3d.png."""
import os, json, numpy as np
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
J = {}
for f in ("joint_center.json", "joint_center_7_28.json"):
    p = os.path.join(HERE, f)
    if os.path.exists(p):
        J.update(json.load(open(p)))
ORDER = [c for c in ("21.png", "28.png", "13.png", "7.png", "2.png") if c in J]   # near -> far from the gauge camera
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 8, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "figure.facecolor": SURF})


def box_edges(lo, hi):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    E = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(c[i] != c[j]) == 1]
    F = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return c, E, F


fig = plt.figure(figsize=(4.2 * len(ORDER), 6.0))
for n, cam in enumerate(ORDER, 1):
    r = J[cam]
    D, h, P = np.array(r["dirs"]), np.array(r["h"]), np.array(r["argmax"])
    gt, cm = np.array(r["gt"]), np.array(r["colmap"])
    lo = np.array([-h[np.argmax(D @ -e)] for e in np.eye(3)]) - gt
    hi = np.array([h[np.argmax(D @ e)] for e in np.eye(3)]) - gt
    P = P - gt
    ax = fig.add_subplot(1, len(ORDER), n, projection="3d", proj_type="ortho", computed_zorder=False)
    c, E, F = box_edges(lo, hi)
    ax.add_collection3d(Poly3DCollection([c[f] for f in F], facecolor=BLUE, alpha=0.08, edgecolor="none"))
    ax.add_collection3d(Line3DCollection([c[list(e)] for e in E], colors=BLUE, linewidths=1.2))
    H = ConvexHull(P)
    ax.add_collection3d(Poly3DCollection([P[s] for s in H.simplices], facecolor=ORANGE, alpha=0.4,
                                         edgecolor=ORANGE, linewidths=0.2))
    ax.scatter(*np.zeros(3), color=INK, s=70, depthshade=False, zorder=10)
    d = cm - gt
    ax.scatter(*d, marker="D", facecolor=SURF, edgecolor=INK, s=70, depthshade=False, zorder=10)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)                                  # true proportions
    ax.set_xlabel("x", labelpad=-8, fontsize=17); ax.set_ylabel("y", labelpad=-8, fontsize=17); ax.set_zlabel("z", labelpad=-8, fontsize=17)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1, 1, 1, 0)); a.set_major_locator(plt.MaxNLocator(2))
    ax.tick_params(labelsize=12, pad=0)
    ax.view_init(elev=22, azim=-58)
    w = hi - lo
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.set_title("box %.2f × %.2f × %.2f\ninner / box volume %.2f" % (*w, H.volume / np.prod(w)),
                 color=INK, fontsize=17, pad=0)
fig.legend([Line2D([], [], color=BLUE, lw=1.5), Line2D([], [], color=ORANGE, lw=6, alpha=0.6),
            Line2D([], [], marker="o", ls="", color=INK, ms=5),
            Line2D([], [], marker="D", ls="", mfc=SURF, mec=INK, ms=5)],
           ["bounding box (outer)", "inner approximation (every point feasible)", "ground truth", "COLMAP"],
           loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=18, markerscale=2)
fig.suptitle("Camera-center sets, rotations fixed at COLMAP's (relative to ground truth, scene units)",
             color=INK, fontsize=20)
fig.subplots_adjust(left=0.0, right=0.98, top=0.86, bottom=0.12, wspace=0.18)
fig.savefig(os.path.join(HERE, "center_sets_3d.png"), dpi=200)
print("-> center_sets_3d.png (%s)" % ", ".join(ORDER))
