"""LEGO spiral 30: uncertainty sets of 3D points, evaluated and plotted (after run_sets_lego_spiral30.sh).

    python points_results.py
Reads out_lego_spiral30/fixedR/ (rotations fixed at COLMAP's) and, if present, out_lego_spiral30/rot/ (+-2 deg).
Follows chair/chair_spiral30/set_results/points500/points_results.py (same two ground truths, same table) and
colmapR_fixed_joint_center/plot_center_3d.py (the poster's camera figure: blue box, orange hull, GT dot, COLMAP diamond).
Ground truth of a point: tri = triangulated from its detections with the GT cameras; depth = lifted from the GT depth maps.
Writes out_lego_spiral30/points_summary.md, points_gt.json and figures/lego_points_*.png."""
import os, sys, json, glob
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "js_local"))
from geom import Scene, registration_order
from colmap_io import read_model

SCENE = os.path.join(HERE, "lego_spiral30"); MODEL = os.path.join(SCENE, "COLMAP results fixedK")
OUT = os.path.join(HERE, "out_lego_spiral30"); FIG = os.path.join(HERE, "figures")
BLUE, ORANGE, INK, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False})
LAB = {"fix": "rotations fixed at COLMAP's", "rot": "rotations unknown ±2° (outer)"}
COL = {"fix": ORANGE, "rot": BLUE}

# ------------------------------------------------------------------ data
RUNS, CENTRES = {}, {}
for key, d, suf in (("fix", "fixedR", "cams.json"), ("rot", "rot", "cams_rot.json")):
    f = glob.glob(os.path.join(OUT, d, "*_known_rotation_*" + suf))
    if f:
        J = json.load(open(f[0])); RUNS[key], CENTRES[key] = J["point_ranges"], J["centre_ranges"]
JOINT = {k: json.load(open(p)) for k, p in (("fix", os.path.join(OUT, "fixedR", "joint_points.json")),
                                            ("rot", os.path.join(OUT, "rot", "joint_points.json"))) if os.path.exists(p)}
pts = sorted(int(k) for k in RUNS["fix"])
_, imgs, _ = read_model(MODEL)
cams = registration_order(SCENE, imgs, 30, MODEL)
sc = Scene(SCENE, MODEL, cams)
gt = sc.load_gt()
gp, Xd = sc.gt_in_gauge(gt, cams, pts)
g1, g2 = gt[sc.imgs[sc.i1].name], gt[sc.imgs[sc.i2].name]
S = abs((g1["R"] @ (g2["c"] - g1["c"]))[0])                  # scene units per gauge unit
n1, n2 = sc.imgs[sc.i1].name, sc.imgs[sc.i2].name


def triangulate(k):                                          # as in the chair's points_results.py
    obs = [(gp[i][0], gp[i][1], x) for i in cams if k in sc.det[i] for x in sc.det[i][k]]
    A, b = [], []
    for R, C, x in obs:
        for r in (R[0] - x[0] * R[2], R[1] - x[1] * R[2]):
            A.append(r); b.append(r @ C)
    X = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    for _ in range(10):
        J, res = [], []
        for R, C, x in obs:
            q = R @ (X - C)
            res += [q[0] / q[2] - x[0], q[1] / q[2] - x[1]]
            J += [(R[0] - q[0] / q[2] * R[2]) / q[2], (R[1] - q[1] / q[2] * R[2]) / q[2]]
        X = X - np.linalg.lstsq(np.array(J), np.array(res), rcond=None)[0]
    err = max(max(abs(R[0] @ (X - C) / (R[2] @ (X - C)) - x[0]), abs(R[1] @ (X - C) / (R[2] @ (X - C)) - x[1]))
              for R, C, x in obs) * sc.f[cams[0]][0]
    return X, err


T = {k: triangulate(k) for k in pts}
json.dump({str(k): dict(depth=Xd[k].tolist() if k in Xd else None, tri=T[k][0].tolist(), tri_max_px=T[k][1]) for k in pts},
          open(os.path.join(OUT, "points_gt.json"), "w"))
Tt = np.array([T[k][0] for k in pts]); terr = np.array([T[k][1] for k in pts])
hasd = np.array([k in Xd for k in pts]); Td = np.array([Xd.get(k, np.full(3, np.nan)) for k in pts])
views = np.array([RUNS["fix"][str(k)]["views"] for k in pts])
colmap = np.array([RUNS["fix"][str(k)]["colmap"] for k in pts])
B = {}
for r, P in RUNS.items():
    lo = np.array([P[str(k)]["lo"] for k in pts], float); hi = np.array([P[str(k)]["hi"] for k in pts], float)
    ok = np.isfinite(hi - lo).all(1)
    B[r] = dict(lo=lo, hi=hi, size=S * (hi - lo), ok=ok, diag=S * np.linalg.norm(hi - lo, axis=1))


def inside(r, X):
    return np.all((X >= B[r]["lo"] - 1e-9) & (X <= B[r]["hi"] + 1e-9), 1)


# ------------------------------------------------------------------ table
md = ["# 500 random 3D points (seed 0), LEGO spiral 30", "",
      "Boxes from the joint LP: 30 cameras, all %d points unknown, windows max(3, 1.5 r) px. Scene units (cameras are 4.03 from"
      " the object, object radius at most 1.30). Axes: camera %s's frame (z = its viewing direction); scale fixed by camera %s;"
      " 1 gauge unit = %.4f scene units." % (len(sc.pts), n1, n2, S), "",
      "| setup | size x | size y | size z | box diagonal | GT inside (triangulated) | GT inside (depth map) | unbounded |",
      "|---|---|---|---|---|---|---|---|"]
for r in RUNS:
    ok = B[r]["ok"]; s = B[r]["size"][ok]
    md.append("| %s | %.3f | %.3f | %.3f | %.3f | %d / %d | %d / %d | %d |"
              % (LAB[r], *np.median(s, 0), np.median(B[r]["diag"][ok]), inside(r, Tt).sum(), len(pts),
                 inside(r, Td)[hasd].sum(), hasd.sum(), (~ok).sum()))
e_t, e_d = S * np.linalg.norm(colmap - Tt, axis=1), S * np.linalg.norm(colmap - Td, axis=1)[hasd]
md += ["", "Sizes are medians over the points. COLMAP's point error (median): %.4f vs triangulated GT, %.4f vs depth-map GT."
       % (np.median(e_t), np.median(e_d)),
       "Triangulated GT, largest reprojection error over a point's detections: median %.2f px, 95th pct %.2f px, max %.1f px."
       % (np.median(terr), np.percentile(terr, 95), terr.max())]
if "rot" in RUNS:
    md.append("Rotations unknown / fixed, median size ratio per axis: %s." % " / ".join(
        "%.1f" % v for v in np.nanmedian(B["rot"]["size"] / B["fix"]["size"], 0)))
for r in RUNS:
    for nm, X, sel in (("triangulated", Tt, np.ones(len(pts), bool)), ("depth-map", Td, hasd)):
        m = sel & ~inside(r, X)
        if m.any():
            md.append("%s: %s GT outside for %d points; views %s; ids %s%s" % (
                LAB[r], nm, m.sum(), dict(zip(*[v.tolist() for v in np.unique(views[m], return_counts=True)])),
                np.array(pts)[m][:12].tolist(), " ..." if m.sum() > 12 else ""))
md += ["", "## Camera centres", "", "| setup | median width (scene units) | GT inside: coordinates | GT inside: cameras |", "|---|---|---|---|"]
for r, C in CENTRES.items():
    w, cin, cc, miss = [], 0, 0, []
    for n, v in C.items():
        lo, hi, g = np.array(v["lo"]), np.array(v["hi"]), np.array(v["gt"])
        f = hi - lo > 1e-12
        w += (S * (hi - lo)[f]).tolist()
        q = (g >= lo - 1e-9) & (g <= hi + 1e-9)
        cin += int(q[f].sum()); cc += int(f.sum())
        if not q[f].all():
            miss.append("%s %s" % (n, "".join(np.array(list("xyz"))[f & ~q])))
    md.append("| %s | %.3f | %d / %d | %d / %d%s |" % (LAB[r], np.median(w), cin, cc, len(C) - len(miss), len(C),
                                                      " (misses %s)" % ", ".join(miss) if miss else ""))


# ------------------------------------------------------------------ joint 3D sets (LP support directions)
def box_edges(lo, hi):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    E = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(c[i] != c[j]) == 1]
    return c, E, [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]


def hull_fix(k):
    return S * np.array(JOINT["fix"][str(k)]["argmax"])


def outer_poly(r, k):
    e = JOINT[r][str(k)]; D, h = np.array(e["dirs"]), np.array(e["h"])
    return S * HalfspaceIntersection(np.c_[D, -h], np.array(e["colmap"])).intersections


idx = {k: m for m, k in enumerate(pts)}
jp = sorted(int(k) for k in JOINT["fix"])
ratio = []
for k in jp:
    P, O = ConvexHull(hull_fix(k)), ConvexHull(outer_poly("fix", k))
    ratio.append((P.volume / np.prod(B["fix"]["size"][idx[k]]), P.volume / O.volume))
ratio = np.array(ratio)
gin = []
for k in jp:
    H = ConvexHull(outer_poly("fix", k)).equations
    gin.append(bool(np.all(H[:, :3] @ (S * Tt[idx[k]]) + H[:, 3] <= 1e-7)))
md += ["", "## Joint 3D sets (rotations fixed, %d of the 500 points, 42 directions each)" % len(jp), "",
       "Inner hull / box volume: median %.2f (range %.2f-%.2f). Inner hull / outer polytope volume: median %.2f."
       % (np.median(ratio[:, 0]), ratio[:, 0].min(), ratio[:, 0].max(), np.median(ratio[:, 1])),
       "Triangulated GT inside the outer polytope: %d / %d." % (sum(gin), len(jp))]
open(os.path.join(OUT, "points_summary.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))

# ------------------------------------------------------------------ figure 1: poster style, five points
order = sorted(jp, key=lambda k: B["fix"]["diag"][idx[k]])
SHOW = [order[int(round(q * (len(order) - 1)))] for q in (0.1, 0.3, 0.5, 0.7, 0.9)]       # size quantiles, not hand-picked
fig = plt.figure(figsize=(4.2 * 5, 6.2))
for n, k in enumerate(SHOW, 1):
    g, cm = S * Tt[idx[k]], S * colmap[idx[k]]
    lo, hi = S * B["fix"]["lo"][idx[k]] - g, S * B["fix"]["hi"][idx[k]] - g
    P = hull_fix(k) - g
    ax = fig.add_subplot(1, 5, n, projection="3d", proj_type="ortho", computed_zorder=False)
    c, E, F = box_edges(lo, hi)
    ax.add_collection3d(Poly3DCollection([c[f] for f in F], facecolor=BLUE, alpha=0.08, edgecolor="none"))
    ax.add_collection3d(Line3DCollection([c[list(e)] for e in E], colors=BLUE, linewidths=1.2))
    H = ConvexHull(P)
    ax.add_collection3d(Poly3DCollection([P[s] for s in H.simplices], facecolor=ORANGE, alpha=0.4, edgecolor=ORANGE, linewidths=0.2))
    ax.scatter(0, 0, 0, color=INK, s=70, depthshade=False, zorder=10)
    ax.scatter(*(cm - g), marker="D", facecolor=SURF, edgecolor=INK, s=70, depthshade=False, zorder=10)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo, zoom=0.92)
    for a, t in ((ax.xaxis, "x"), (ax.yaxis, "y"), (ax.zaxis, "z")):
        a.set_pane_color((1, 1, 1, 0)); a.set_major_locator(plt.MaxNLocator(2)); a.set_ticklabels([])
        getattr(ax, "set_%slabel" % t)(t, labelpad=-8, fontsize=17)
    ax.view_init(elev=22, azim=-58)
    w = hi - lo
    ax.set_title("point %d, seen by %d cameras\nbox %.2f × %.2f × %.2f\ninner / box volume %.2f"
                 % (k, views[idx[k]], *w, H.volume / np.prod(w)), color=INK, fontsize=16, pad=0)
fig.legend([Line2D([], [], color=BLUE, lw=1.5), Line2D([], [], color=ORANGE, lw=6, alpha=0.6),
            Line2D([], [], marker="o", ls="", color=INK, ms=5), Line2D([], [], marker="D", ls="", mfc=SURF, mec=INK, ms=5)],
           ["bounding box (outer)", "inner approximation (every point feasible)", "ground truth", "COLMAP"],
           loc="lower center", ncol=4, frameon=False, fontsize=18, markerscale=2)
fig.suptitle("LEGO: 3D-point sets, rotations fixed at COLMAP's (relative to ground truth, scene units; panels scaled separately)",
             color=INK, fontsize=20)
fig.subplots_adjust(left=0.0, right=0.98, top=0.80, bottom=0.12, wspace=0.18)
fig.savefig(os.path.join(FIG, "lego_points_sets_3d.png"), dpi=200); plt.close(fig)

# ------------------------------------------------------------------ figure 2: the whole model with the sets
allX = S * np.array([sc.point(k) for k in sc.pts]); rgb = np.array([sc.pts[k].rgb for k in sc.pts]) / 255.0
R1 = g1["R"]                                                 # gauge frame = camera 1's axes; R1.T turns it to world axes
W = lambda X: np.atleast_2d(X) @ R1 + g1["c"]                # display only: GT pose of camera 1 (z up)
cloud = W(allX); near = np.linalg.norm(cloud, axis=1) < 1.5


def scene_panel(ax, r, ids, title, lim):
    ax.scatter(*cloud[near].T, c=rgb[near], s=5, depthshade=False, lw=0)
    for k in ids:
        c, E, F = box_edges(S * B[r]["lo"][idx[k]], S * B[r]["hi"][idx[k]]); c = W(c)
        if r == "fix" and str(k) in JOINT["fix"]:
            P = hull_fix(k); H = ConvexHull(P); P = W(P)
            ax.add_collection3d(Poly3DCollection([P[s] for s in H.simplices], facecolor=ORANGE, alpha=0.35, edgecolor="none"))
        ax.add_collection3d(Line3DCollection([c[list(e)] for e in E], colors=BLUE, linewidths=0.9, alpha=0.9))
    q = W(S * colmap[[idx[k] for k in ids]])
    ax.scatter(*q.T, marker="D", facecolor=SURF, edgecolor=INK, s=30, linewidths=0.9, depthshade=False, zorder=10)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim); ax.set_box_aspect((1, 1, 1), zoom=1.4)
    ax.view_init(elev=24, azim=VIEW); ax.set_axis_off(); ax.set_title(title, color=INK, fontsize=13, pad=0)


OV = [int(k) for k in np.random.default_rng(2).choice(jp, 20, replace=False)]          # 20 of the 60, random
c1 = g1["c"]; VIEW = float(np.degrees(np.arctan2(c1[1], c1[0]))) + 35
keys = [r for r in ("fix", "rot") if r in RUNS]
fig = plt.figure(figsize=(8 * len(keys), 8.4))
for n, r in enumerate(keys, 1):
    ax = fig.add_subplot(1, len(keys), n, projection="3d", proj_type="ortho", computed_zorder=False)
    ids = OV if r == "fix" else SHOW[:3]
    scene_panel(ax, r, ids, "%s\n%d points shown; median box diagonal of all 500: %.2f"
                % (LAB[r], len(ids), np.median(B[r]["diag"][B[r]["ok"]])), 1.1 if r == "fix" else
                1.15 * max(np.abs(W(S * np.array([B[r][e][idx[k]] for e in ("lo", "hi") for k in ids]))).max(), 1.1))
fig.legend([Line2D([], [], color=BLUE, lw=1.5), Line2D([], [], color=ORANGE, lw=6, alpha=0.6),
            Line2D([], [], marker="D", ls="", mfc=SURF, mec=INK, ms=5), Line2D([], [], marker=".", ls="", color="#b98d2f", ms=7)],
           ["box (outer)", "joint set, inner hull (fixed rotations)", "COLMAP point with its set", "all COLMAP points (image colour)"],
           loc="lower center", ncol=4, frameon=False, fontsize=12)
fig.suptitle("LEGO spiral 30: COLMAP points with their uncertainty sets (true scale within each panel; right panel zoomed out to fit the boxes)"
             if len(keys) > 1 else "LEGO spiral 30: COLMAP points with their uncertainty sets", color=INK, fontsize=15)
fig.subplots_adjust(left=0, right=1, top=0.86, bottom=0.06, wspace=0)
fig.savefig(os.path.join(FIG, "lego_points_overview.png"), dpi=200); plt.close(fig)

# ------------------------------------------------------------------ figure 3: sizes per axis, and size against views
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
ax = axs[0]
d = np.concatenate([B[r]["diag"][B[r]["ok"]] for r in keys]); bins = np.logspace(np.log10(d.min() * .9), np.log10(d.max() * 1.1), 40)
for r in keys:
    v = B[r]["diag"][B[r]["ok"]]
    ax.hist(v, bins=bins, color=COL[r], alpha=0.75, edgecolor=SURF, label="%s (median %.2f)" % (LAB[r], np.median(v)))
    ax.axvline(np.median(v), color=COL[r], lw=2)
ax.set_xscale("log"); ax.set_xlabel("box diagonal (scene units)"); ax.set_ylabel("points"); ax.legend(frameon=False, fontsize=9)
ax.set_ylim(0, ax.get_ylim()[1] * 1.25); ax.set_title("Point box sizes, 500 random points", loc="left", color=INK, fontsize=11)
ax = axs[1]; vs = np.unique(views)
for r in keys:
    ok = B[r]["ok"]
    ax.scatter(views[ok], B[r]["diag"][ok], s=8, color=COL[r], alpha=0.3, lw=0)
    ax.plot(vs, [np.median(B[r]["diag"][ok & (views == v)]) if (ok & (views == v)).any() else np.nan for v in vs],
            color=COL[r], marker="o", mec=SURF, lw=2, label=LAB[r] + " (median)")
ax.set_yscale("log"); ax.set_xlabel("number of cameras that see the point"); ax.set_ylabel("box diagonal (scene units)")
ax.set_xticks(vs); ax.legend(frameon=False, fontsize=9); ax.set_title("Box size vs number of views", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "lego_points_sizes.png"), dpi=200); plt.close(fig)
print("-> out_lego_spiral30/points_summary.md, figures/lego_points_sets_3d.png, lego_points_overview.png, lego_points_sizes.png")
