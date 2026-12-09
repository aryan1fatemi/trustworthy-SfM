"""Camera-centre boxes of the joint McCormick runs, seen along camera 22's y axis -> centre_boxes.png"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
H = os.path.dirname(os.path.abspath(__file__)); SC = os.path.dirname(os.path.dirname(H))
sys.path.insert(0, os.path.join(SC, "..", "..", "joint_sets"))
from geom import Scene, registration_order
from colmap_io import read_model
M = os.path.join(SC, "COLMAP results exhaustive")
cams = registration_order(SC, read_model(M)[1], 30, M); sc = Scene(SC, M, cams)
X = np.array([sc.point(k) for k in sc.pts if len(sc.pts[k].image_ids) >= 4])
fig, ax = plt.subplots(1, 3, figsize=(15, 5.6), sharex=True, sharey=True)
for a, (f, t) in zip(ax, (("rot0.001_depth50", "Rotations fixed (±0.001°)"), ("rot1_depth50", "Rotations unknown, ±1°"),
                          ("rot2_depth50", "Rotations unknown, ±2°"))):
    J = json.load(open(os.path.join(H, f + ".json")))
    a.scatter(X[:, 0], X[:, 2], s=1, c="#b5b4ae", lw=0, label="COLMAP points")
    for n, c in enumerate(J["cameras"].values()):
        lo, hi = c["lo"], c["hi"]
        a.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2], fc="#2a78d614", ec="#2a78d6", lw=1.2,
                              label=None if n else "set (box) of one camera centre"))
    g = np.array([c["gt"] for c in J["cameras"].values()])
    a.scatter(g[:, 0], g[:, 2], s=26, c="#1b1b1a", ec="white", lw=.8, zorder=3, label="true centre")
    a.set_title("%s\nmedian width %.2f, GT inside %d / 29" % (t, J["median_widest_axis"], sum(c["gt_inside"] for c in J["cameras"].values())), fontsize=12)
    a.set_aspect("equal"); a.set_xlabel("x (gauge units)"); a.grid(color="#eceae5", lw=.6); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
ax[0].set_ylabel("z (gauge units)")
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(os.path.join(H, "centre_boxes.png"), dpi=150)
