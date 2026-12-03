"""Tables and plots for joint_pose_rot.json (server run, rotations unknown within +-2 deg per axis, 5 cameras).
Run in this folder:  python pose_results.py
Per camera j, u = (C_j, delta_j) with R_j = R_COLMAP,j Exp(delta_j); centers in scene units, rotations in degrees.
  Q_out  = { u : d . u <= h_out(d) for the 104 directions }   contains every feasible pose of camera j (guaranteed)
  feasible poses u_d (104 per camera): each has a completion (other poses, all points) checked exactly
Writes pose_summary.md, pose_center_regions.png, pose_coupling.png."""
import os, json, numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(HERE, "joint_pose_rot.json")))
S, SR = 1.169788407255108, J["settings"]["rot_scale_deg"]
SCALE = np.r_[[S] * 3, [SR] * 3]                        # u (gauge, delta / s_rot) -> (scene units, degrees)
NAMES = ["C_x", "C_y", "C_z", "δ_x", "δ_y", "δ_z"]
UNIT = ["scene units"] * 3 + ["deg"] * 3
C_OUT, C_IN = "#2a78d6", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})


def support(Dm, h, c):
    """max c . u over Q_out (6D LP)."""
    r = linprog(-c, A_ub=Dm, b_ub=h, bounds=[(None, None)] * 6, method="highs")
    return -r.fun if r.status == 0 else np.inf


def proj2d(Dm, h, i, j, n=72):
    """vertices of the projection of Q_out onto coordinates (i, j), from 2D support values."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    dirs, hs = [], []
    for t in th:
        c = np.zeros(6); c[i], c[j] = np.cos(t), np.sin(t)
        dirs.append([np.cos(t), np.sin(t)]); hs.append(support(Dm, h, c))
    dirs, hs = np.array(dirs), np.array(hs)
    return dirs, hs


cams = list(J["cameras"])
data = {}
for c in cams:
    e = J["cameras"][c]
    Dm = np.array([r["d"] for r in e["outer"]]); h = np.array([r["h"] for r in e["outer"]])
    U = np.array([r["u"] for r in e["inner"] if r.get("u") is not None])
    gt, cm = np.array(e["gt"]), np.array(e["colmap"])
    lo = np.array([-support(Dm, h, -np.eye(6)[q]) for q in range(6)])
    hi = np.array([support(Dm, h, np.eye(6)[q]) for q in range(6)])
    data[c] = dict(D=Dm, h=h, U=U, gt=gt, cm=cm, lo=lo, hi=hi)

# ------------------------------------------------------------------ table
md = ["# Joint pose regions, rotations unknown (R = R_COLMAP Exp(delta), |delta_a| <= 2 deg), chair spiral 30", "",
      "Server run joint_pose_rot.py: 104 directions in (C, delta) per camera; outer = linearised LP with certified slack;"
      " feasible poses = trust-region search, every one checked exactly (largest row violation %.1e <= 0)."
      % max(r["max_violation"] for e in J["cameras"].values() for r in e["inner"]), "",
      "Widths: Q_out = outer (contains every feasible pose); feas = spread of the 104 feasible poses found (each one is"
      " consistent; the true range is at least this wide). Centers in scene units, rotations in degrees.", "",
      "| camera | | C_x | C_y | C_z | δ_x | δ_y | δ_z | GT in Q_out | GT δ (deg) |", "|---|---|---|---|---|---|---|---|---|---|"]
for c in cams:
    d = data[c]
    wo = (d["hi"] - d["lo"]) * SCALE
    wf = (d["U"].max(0) - d["U"].min(0)) * SCALE
    gin = bool(np.all(d["D"] @ d["gt"] <= d["h"] + 1e-9))
    md.append("| %s | Q_out | %s | %s | %s |" % (c, " | ".join("%.2f" % v for v in wo), gin,
                                                " / ".join("%.2f" % v for v in d["gt"][3:] * SR)))
    md.append("| | feas | %s | | |" % " | ".join("%.2f" % v for v in wf))
    d["wo"], d["wf"] = wo, wf


# coupling: area of the 2D projection of Q_out relative to its bounding box (1 = no coupling, small = thin diagonal band)
def area_ratio(c, i, j):
    d = data[c]
    dirs, hs = proj2d(d["D"], d["h"], i, j)
    V = HalfspaceIntersection(np.hstack([dirs, -hs[:, None]]), np.r_[d["cm"][i], d["cm"][j]]).intersections
    A = ConvexHull(V).volume
    return A / ((d["hi"][i] - d["lo"][i]) * (d["hi"][j] - d["lo"][j])), V


md += ["", "## Center-rotation coupling", "",
       "Correlation between center and rotation components over the 104 feasible poses of each camera"
       " (|r| near 1: moving the center along that axis is compensated by a rotation about the other axis)."
       " The outer region does not show the coupling: its 2D projections fill %.0f-%.0f%% of their bounding box,"
       " because the linearisation slack inflates every direction.", "",
       "| camera | " + " | ".join("C_%s,δ_%s" % (a, b) for a in "xyz" for b in "xyz") + " | most coupled |",
       "|---|" + "---|" * 10]
best, ratios = {}, []
for c in cams:
    R = np.corrcoef(data[c]["U"].T)[:3, 3:]
    a, b = np.unravel_index(np.argmax(np.abs(R)), R.shape)
    ar, V = area_ratio(c, a, 3 + b)
    ratios.append(ar)
    best[c] = ((a, 3 + b), {(a, 3 + b): (ar, V)}, R[a, b])
    md.append("| %s | %s | %s, %s (r = %.2f) |" % (c, " | ".join("%.2f" % R[i, j] for i in range(3) for j in range(3)),
                                                  NAMES[a], NAMES[3 + b], R[a, b]))
md[md.index(next(l for l in md if "bounding box," in l))] = md[md.index(next(l for l in md if "bounding box," in l))] % (100 * min(ratios), 100 * max(ratios))
open(os.path.join(HERE, "pose_summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))

# ------------------------------------------------------------------ center regions (3D projections)
pairs = [(0, 1), (0, 2), (1, 2)]
fig, axs = plt.subplots(len(cams), 3, figsize=(10.5, 3.1 * len(cams)))
for row, c in zip(axs, cams):
    d = data[c]
    for ax, (a, b) in zip(row, pairs):
        dirs, hs = proj2d(d["D"], d["h"], a, b)
        Vo = HalfspaceIntersection(np.hstack([dirs, -hs[:, None]]), np.r_[d["cm"][a], d["cm"][b]]).intersections
        q = (Vo - d["gt"][[a, b]]) * S
        ax.add_patch(Polygon(q[ConvexHull(q).vertices], closed=True, fc=C_OUT, alpha=0.22, ec=C_OUT, lw=1.2))
        P = (d["U"][:, [a, b]] - d["gt"][[a, b]]) * S
        ax.add_patch(Polygon(P[ConvexHull(P).vertices], closed=True, fc=C_IN, alpha=0.5, ec=C_IN, lw=1.2))
        ax.plot(P[:, 0], P[:, 1], ".", color=C_IN, ms=3)
        ax.plot(0, 0, "o", color=INK, ms=5, zorder=5)
        m = (d["cm"][[a, b]] - d["gt"][[a, b]]) * S
        ax.plot(m[0], m[1], "D", mfc=SURF, mec=INK, mew=1.2, ms=5, zorder=6)
        ax.set_xlabel("%s − GT" % NAMES[a]); ax.set_ylabel("%s − GT" % NAMES[b])
        ax.set_aspect("equal", adjustable="datalim"); ax.autoscale_view()
    row[0].set_title("camera %s" % c, loc="left", color=INK, fontsize=10)
leg = [Line2D([], [], color=C_OUT, lw=7, alpha=0.35), Line2D([], [], color=C_IN, lw=7, alpha=0.6),
       Line2D([], [], marker="o", ls="", color=INK, ms=5), Line2D([], [], marker="D", ls="", mfc=SURF, mec=INK, mew=1.2, ms=5)]
fig.legend(leg, ["outer region (contains every feasible center)", "feasible centers found (dots) and their hull",
                 "ground truth", "COLMAP"], loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=4, frameon=False)
fig.suptitle("Joint center region, rotations unknown within ±2° (scene units, relative to GT, camera 22's axes)",
             color=INK, y=0.995, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.955))
fig.savefig(os.path.join(HERE, "pose_center_regions.png"), dpi=200); plt.close(fig)

# ------------------------------------------------------------------ center-rotation coupling: most coupled pair + one more
fig, axs = plt.subplots(1, len(cams), figsize=(3.3 * len(cams), 3.6))
for ax, c in zip(axs, cams):
    d = data[c]
    (a, b), rs, rr = best[c]
    V = rs[(a, b)][1]
    q = (V - d["gt"][[a, b]]) * SCALE[[a, b]]
    ax.add_patch(Polygon(q[ConvexHull(q).vertices], closed=True, fc=C_OUT, alpha=0.22, ec=C_OUT, lw=1.2))
    P = (d["U"][:, [a, b]] - d["gt"][[a, b]]) * SCALE[[a, b]]
    ax.add_patch(Polygon(P[ConvexHull(P).vertices], closed=True, fc=C_IN, alpha=0.5, ec=C_IN, lw=1.2))
    ax.plot(P[:, 0], P[:, 1], ".", color=C_IN, ms=3)
    ax.plot(0, 0, "o", color=INK, ms=5, zorder=5)
    m = (d["cm"][[a, b]] - d["gt"][[a, b]]) * SCALE[[a, b]]
    ax.plot(m[0], m[1], "D", mfc=SURF, mec=INK, mew=1.2, ms=5, zorder=6)
    ax.set_xlabel("%s − GT (%s)" % (NAMES[a], UNIT[a])); ax.set_ylabel("%s − GT (deg)" % NAMES[b])
    ax.set_title("camera %s   r = %.2f" % (c, rr), loc="left", color=INK, fontsize=10)
    ax.autoscale_view()
fig.legend(leg, ["outer region", "feasible poses found and their hull", "ground truth", "COLMAP (δ = 0)"],
           loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=4, frameon=False)
fig.suptitle("Feasible poses: center and rotation compensate each other (most correlated pair per camera; outer region = blue)",
             color=INK, y=0.995, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(os.path.join(HERE, "pose_coupling.png"), dpi=200); plt.close(fig)
print("written: pose_summary.md, pose_center_regions.png, pose_coupling.png")
