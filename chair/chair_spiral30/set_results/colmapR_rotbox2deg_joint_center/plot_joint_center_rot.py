"""Summary and 2D views of joint_center_rot.json (rotations unknown within +-2 deg); also overlays the fixed-R region
from ../colmapR_fixed_joint_center/joint_center.json when present.
  P_out    = intersection of { c : d . c <= h_out(d) }   contains the joint center region P_j (guaranteed)
  inner pts = c_d, centers of exactly-checked feasible scenes (each lies in P_j); P_in = their convex hull
Writes joint_center_rot_summary.txt and joint_center_rot_regions.png."""
import os, json, numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(HERE, "joint_center_rot.json")))
FX = os.path.join(HERE, "..", "colmapR_fixed_joint_center", "joint_center.json")
FX = json.load(open(FX)) if os.path.exists(FX) else {}
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})


def widths(V):
    V = V - V.mean(0)
    ax = V.max(0) - V.min(0)
    _, _, Vt = np.linalg.svd(V, full_matrices=False)
    pr = (V @ Vt.T).max(0) - (V @ Vt.T).min(0)
    return ax, pr


def outer_poly(dirs, h, interior):
    hs = HalfspaceIntersection(np.hstack([dirs, -h[:, None]]), interior)
    return hs.intersections


lines, res = [], {}
for cam, r in J.items():
    gt, cm = np.array(r["gt"]), np.array(r["colmap"])
    e = dict(gt=gt, cm=cm)
    if r["outer"]["h"]:
        Do, ho = np.array(r["outer"]["dirs"]), np.array(r["outer"]["h"])
        Vo = outer_poly(Do, ho, cm)
        e["Vo"] = Vo
        ax, pr = widths(Vo)
        vol = ConvexHull(Vo).volume
        lines.append("%s P_out (%d dirs): axis widths %s  principal widths %s  equal-volume cube side %.3f  GT inside: %s"
                     % (cam, len(ho), np.round(ax, 3), np.round(pr, 3), vol ** (1 / 3), bool(np.all(Do @ gt <= ho + 1e-9))))
    ci = [c for c in r["inner"]["c"] if c is not None]
    if len(ci) >= 4:
        P = np.array(ci)
        e["P"] = P
        ax, pr = widths(P)
        vol = ConvexHull(P).volume
        mdl = np.array(r["inner"]["max_delta_deg"])
        lines.append("%s P_in  (%d pts): axis widths %s  principal widths %s  equal-volume cube side %.3f  "
                     "max |delta| at the points: median %.2f deg"
                     % (cam, len(P), np.round(ax, 3), np.round(pr, 3), vol ** (1 / 3), np.median(mdl)))
        if "Vo" in e:
            lines.append("%s P_in / P_out volume %.2f" % (cam, vol / ConvexHull(e["Vo"]).volume))
    if cam in FX:
        f = FX[cam]
        e["Vf"] = outer_poly(np.array(f["dirs"]), np.array(f["h"]), np.array(f["argmax"]).mean(0))
    res[cam] = e
txt = "\n".join(lines)
open(os.path.join(HERE, "joint_center_rot_summary.txt"), "w").write(txt + "\n")
print(txt)

pairs = [(0, 1), (0, 2), (1, 2)]
fig, axs = plt.subplots(len(res), 3, figsize=(10, 3.2 * len(res)))
for row, (cam, e) in zip(np.atleast_2d(axs), res.items()):
    for ax, (a, b) in zip(row, pairs):
        for key, col, al in (("Vo", BLUE, 0.25), ("P", ORANGE, 0.6), ("Vf", AQUA, 0.8)):
            if key in e:
                q = e[key][:, [a, b]] - e["gt"][[a, b]]
                hv = ConvexHull(q).vertices
                ax.add_patch(Polygon(q[hv], closed=True, facecolor=col, alpha=al, edgecolor=col, linewidth=1))
        if "P" in e:
            q = e["P"][:, [a, b]] - e["gt"][[a, b]]
            ax.plot(q[:, 0], q[:, 1], ".", color=ORANGE, ms=3)
        ax.plot(0, 0, "o", color=INK, ms=5, zorder=4)
        d = e["cm"][[a, b]] - e["gt"][[a, b]]
        ax.plot(d[0], d[1], "D", mfc=SURF, mec=INK, mew=1.2, ms=5, zorder=5)
        ax.set_xlabel("%s − GT" % "xyz"[a]); ax.set_ylabel("%s − GT" % "xyz"[b])
        ax.set_aspect("equal", adjustable="datalim"); ax.autoscale_view()
    row[0].set_title("camera %s" % cam, loc="left", color=INK, fontsize=10)
fig.legend([Line2D([], [], color=BLUE, lw=6, alpha=0.25), Line2D([], [], color=ORANGE, lw=6, alpha=0.6),
            Line2D([], [], color=AQUA, lw=6, alpha=0.8), Line2D([], [], marker="o", ls="", color=INK, ms=5),
            Line2D([], [], marker="D", ls="", mfc=SURF, mec=INK, mew=1.2, ms=5)],
           ["outer P_out (rotations ±2°)", "hull of feasible centers found", "rotations fixed at COLMAP's",
            "ground truth", "COLMAP"], loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=5, frameon=False, fontsize=9)
fig.suptitle("Joint center region, rotations unknown within ±2° (projections onto axis pairs; scene units, camera 22's axes)",
             color=INK, y=0.995, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(HERE, "joint_center_rot_regions.png"), dpi=200)
print("-> joint_center_rot_regions.png")
