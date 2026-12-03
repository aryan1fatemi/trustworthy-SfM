"""Presentation figures and tables, chair spiral 30. Run in this folder:  python make_presentation.py
Compares the three setups (all: windows eps_ik = max(3, 1.5 r_ik) px, all 20825 detections, points unknown,
gauge camera 22 = origin, x of camera 20 = -1; lengths in scene units, 1 gauge unit = 1.1698):
  A  rotations fixed at GT          (ablation)          ../gtR_fixed_mult_eps3/gtR_sets.json
  B  rotations fixed at COLMAP's                        ../colmapR_rotbox2deg_mult_eps3/inner_mult_eps3.json (fixed_R)
                                                        ../colmapR_fixed_joint_center/joint_center.json
  C  rotations unknown, |delta| <= 2 deg per axis       outer: ..._known_rotation_30cams_rot.json
                                                        inner: inner_mult_eps3.json; joint: ../colmapR_rotbox2deg_joint_center
Writes: summary_table.md / .png, widths_along_spiral.png, gt_position.png, joint_center_fixed.png,
        joint_center_compare.png"""
import os, json, numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.join(HERE, "..")
S = 1.169788407255108
ROT = os.path.join(UP, "colmapR_rotbox2deg_mult_eps3")
O = json.load(open(os.path.join(ROT, "chair_spiral30_COLMAP_results_exhaustive_known_rotation_30cams_rot.json")))
I = json.load(open(os.path.join(ROT, "inner_mult_eps3.json")))["ranges"]
G = json.load(open(os.path.join(UP, "gtR_fixed_mult_eps3", "gtR_sets.json")))
FX = json.load(open(os.path.join(UP, "colmapR_fixed_joint_center", "joint_center.json")))
JR = [json.loads(l) for l in open(os.path.join(UP, "colmapR_rotbox2deg_joint_center", "joint_center_rot.jsonl"))]

# categorical slots 1-4 (validated: dataviz validate_palette.js, light surface); fixed order = setup identity
C_GT, C_CM, C_IN, C_OUT = "#1baf7a", "#eb6834", "#eda100", "#2a78d6"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 2})
cams = sorted(O["centre_ranges"], key=lambda s: int(s.split(".")[0]))
num = [int(c.split(".")[0]) for c in cams]
LAB = {"A": "A  rotations = GT (ablation)", "B": "B  rotations = COLMAP's",
       "Ci": "C  rotations unknown ±2°: inner", "Co": "C  rotations unknown ±2°: outer"}


# ------------------------------------------------------------------ per coordinate: width, GT inside
def coords():
    """rows: camera, axis, gt, colmap, and (lo, hi) of every set, gauge units."""
    out = []
    for c in cams:
        r = O["centre_ranges"][c]
        for q, ax in enumerate("xyz"):
            if r["lo"][q] == r["hi"][q]:
                continue                                   # fixed by the gauge (x of camera 20)
            e = dict(cam=c, q=q, gt=r["gt"][q], colmap=r["colmap"][q], Co=(r["lo"][q], r["hi"][q]))
            g = G["centre_ranges"][c]
            e["A"] = (g["lo"][q], g["hi"][q])
            if ax in I.get(c, {}):
                e["B"] = tuple(I[c][ax]["fixed_R"]); e["Ci"] = tuple(I[c][ax]["inner"])
            out.append(e)
    return out


R = coords()
inside = lambda e, k: e[k][0] - 1e-9 <= e["gt"] <= e[k][1] + 1e-9
rows = []
for k, guar in (("A", "exact at GT rotations (not available in practice)"),
                ("B", "exact at COLMAP's rotations; GT not guaranteed"),
                ("Ci", "every endpoint is a checked feasible scene (true range reaches at least this far)"),
                ("Co", "contains every feasible value: GT guaranteed under the assumptions")):
    E = [e for e in R if k in e]
    w = {q: [S * (e[k][1] - e[k][0]) for e in E if e["q"] == q] for q in range(3)}
    allw = [S * (e[k][1] - e[k][0]) for e in E]
    cin = {}
    for e in E:
        cin.setdefault(e["cam"], []).append(inside(e, k))
    rows.append(dict(k=k, guar=guar, wx=np.median(w[0]), wy=np.median(w[1]), wz=np.median(w[2]), w=np.median(allw),
                     gin="%d / %d" % (sum(inside(e, k) for e in E), len(E)),
                     cin="%d / %d" % (sum(all(v) for v in cin.values()), len(cin))))
err = np.array([S * np.linalg.norm(np.subtract(O["centre_ranges"][c]["colmap"], O["centre_ranges"][c]["gt"])) for c in cams])
rot_err = np.array([np.degrees(np.linalg.norm(np.radians(O["rotation_ranges"][c]["gt_deg"]))) for c in cams
                    if c in O["rotation_ranges"]])

md = ["# Camera-center sets, chair spiral 30 (29 free cameras, 86 free center coordinates)", "",
      "Windows eps_ik = max(3, 1.5 r_ik) px on all 20825 detections; all 5254 points unknown; gauge: camera 22 = origin,"
      " x of camera 20 = -1. Widths: median over cameras, scene units (cameras are 4.03 from the object).", "",
      "| setup | width x | width y | width z | width (all) | GT inside: coordinates | GT inside: cameras (all 3) | what the set means |",
      "|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append("| %s | %.3f | %.3f | %.3f | **%.3f** | %s | %s | %s |" % (LAB[r["k"]], r["wx"], r["wy"], r["wz"], r["w"], r["gin"], r["cin"], r["guar"]))
md += ["", "COLMAP's error (for scale): center median %.3f (max %.3f) scene units; rotation median %.2f deg (max %.2f)."
       % (np.median(err), err.max(), np.median(rot_err), rot_err.max()),
       "Rotation ranges in C: the full +-2 deg box for every camera and axis except delta_x of 21 and 23; true rotation inside 29 / 29.",
       "Ratios (median per coordinate): B / A %.2f, inner / outer %.2f, inner / B %.1f, outer / A %.1f."
       % tuple(np.median([(e[k1][1] - e[k1][0]) / (e[k2][1] - e[k2][0]) for e in R if k1 in e and k2 in e])
               for k1, k2 in (("B", "A"), ("Ci", "Co"), ("Ci", "B"), ("Co", "A"))),
       "Earlier budget ablation (GT rotations, fixed eps = 3 px, 'far' detections removed with the mesh GT): "
       "per-image budget Delta_i shrinks the box ranges to 0.905x (median), GT inside 29 / 29."]
open(os.path.join(HERE, "summary_table.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))

# table as an image for slides
fig, ax = plt.subplots(figsize=(12, 2.6)); ax.axis("off")
cells = [[LAB[r["k"]], "%.3f" % r["wx"], "%.3f" % r["wy"], "%.3f" % r["wz"], "%.3f" % r["w"], r["gin"], r["cin"]] for r in rows]
cells.append(["COLMAP's center error (for scale)", "", "", "", "%.3f" % np.median(err), "", ""])
t = ax.table(cellText=cells, colLabels=["setup", "width x", "width y", "width z", "width (all)", "GT inside\n(coordinates)",
                                        "GT inside\n(cameras)"], loc="center", cellLoc="center", colLoc="center")
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.6)
for (i, j), c in t.get_celld().items():
    c.set_edgecolor(GRID); c.set_facecolor(SURF)
    if i == 0:
        c.set_text_props(color=INK, weight="bold")
    if j == 0:
        c.set_text_props(ha="left"); c._loc = "left"
t.auto_set_column_width([0])
ax.set_title("Camera-center range widths, median over 29 cameras (scene units)", color=INK, loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "summary_table.png"), dpi=200); plt.close(fig)

# ------------------------------------------------------------------ widths along the spiral
fig, axs = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
xs = np.arange(len(cams))
for q, ax in enumerate(axs):
    # A drawn wide underneath, B thin on top: the two nearly coincide (B / A = 1.03)
    for k, col, mk, lw, ms in (("Co", C_OUT, "o", 2, 4.5), ("Ci", C_IN, "s", 2, 4.5), ("A", C_GT, "D", 4.5, 6),
                               ("B", C_CM, "^", 1.4, 3.5)):
        y = []
        for c in cams:
            e = next((e for e in R if e["cam"] == c and e["q"] == q and k in e), None)
            y.append(S * (e[k][1] - e[k][0]) if e else np.nan)
        ax.plot(xs, y, color=col, marker=mk, ms=ms, lw=lw, mec=SURF, mew=0.8)
    ec = [S * abs(O["centre_ranges"][c]["colmap"][q] - O["centre_ranges"][c]["gt"][q]) for c in cams]
    ec = [v if v > 1e-9 else np.nan for v in ec]                     # x of camera 20: fixed by the gauge
    ax.plot(xs, ec, color=MUTED, ls="--", lw=1.2)
    ax.set_yscale("log"); ax.set_ylabel("%s width (scene units)" % "xyz"[q])
axs[-1].set_xticks(xs); axs[-1].set_xticklabels(num, fontsize=8)
axs[-1].set_xlabel("camera (spiral order; 22 = gauge origin, 20 fixes the scale on x)")
axs[0].legend([Line2D([], [], color=c, marker=m, ms=5, lw=w) for c, m, w in ((C_OUT, "o", 2), (C_IN, "s", 2), (C_CM, "^", 1.4), (C_GT, "D", 4.5))]
              + [Line2D([], [], color=MUTED, ls="--", lw=1.2)],
              [LAB["Co"], LAB["Ci"], LAB["B"], LAB["A"], "|COLMAP − GT| (for scale)"], frameon=False, fontsize=9,
              ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.suptitle("Camera-center range width per camera and axis (log scale)", color=INK, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "widths_along_spiral.png"), dpi=200); plt.close(fig)

# ------------------------------------------------------------------ where GT sits inside each range
fig, ax = plt.subplots(figsize=(9, 3.6))
bins = np.linspace(-0.25, 1.25, 31)
for k, col in (("Co", C_OUT), ("Ci", C_IN), ("B", C_CM), ("A", C_GT)):
    p = [(e["gt"] - e[k][0]) / (e[k][1] - e[k][0]) for e in R if k in e and e[k][1] > e[k][0]]
    ax.hist(np.clip(p, -0.25, 1.25), bins=bins, histtype="step", color=col, lw=2, label=LAB[k])
for v in (0, 1):
    ax.axvline(v, color=INK2, lw=1)
ax.set_xlabel("relative GT position in the range  (0 = lower end, 1 = upper end; outside = GT not in the range; clipped at ±0.25)")
ax.set_ylabel("coordinates")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Where the true center lies inside each range (86 coordinates)", color=INK, loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "gt_position.png"), dpi=200); plt.close(fig)


# ------------------------------------------------------------------ joint center regions
def outer_V(dirs, h, interior):
    return HalfspaceIntersection(np.hstack([np.array(dirs), -np.array(h)[:, None]]), np.asarray(interior, float)).intersections


reg = {}
for c in FX:
    e = dict(gt=np.array(FX[c]["gt"]), cm=np.array(FX[c]["colmap"]))
    e["B_out"] = outer_V(FX[c]["dirs"], FX[c]["h"], np.mean(FX[c]["argmax"], 0)); e["B_in"] = np.array(FX[c]["argmax"])
    g = G["joint"][c]
    e["A_out"] = outer_V(g["dirs"], g["h"], np.mean(g["argmax"], 0)); e["A_in"] = np.array(g["argmax"])
    o = [r for r in JR if r["part"] == "outer" and r["cam"] == c and r.get("h") is not None]
    if len(o) >= 10:
        e["C_out"] = outer_V([r["d"] for r in o], [r["h"] for r in o], e["cm"])
    i = [r["c"] for r in JR if r["part"] == "inner" and r["cam"] == c and r.get("c") is not None]
    if len(i) >= 4:
        e["C_pts"] = np.array(i)
    reg[c] = e


def vol(V):
    return ConvexHull(V).volume


def princ(V):
    V = V - V.mean(0)
    _, _, Vt = np.linalg.svd(V, full_matrices=False)
    P = V @ Vt.T
    return P.max(0) - P.min(0)


jl = ["", "## Joint center regions (3 cameras; 42 directions; scene units)", "",
      "| camera | set | per-axis widths x / y / z | principal widths | equal-volume cube side | GT inside |", "|---|---|---|---|---|---|"]
for c, e in reg.items():
    for key, lab in (("A_out", "A outer polytope (exact LP, rotations = GT)"), ("A_in", "A hull of maximisers"),
                     ("B_out", "B outer polytope (rotations = COLMAP's)"), ("B_in", "B hull of maximisers"),
                     ("C_out", "C outer polytope (rotations unknown)"), ("C_pts", "C hull of checked feasible centers")):
        if key not in e:
            continue
        V = e[key]
        H = ConvexHull(V)
        gin = bool(np.all(H.equations[:, :3] @ e["gt"] + H.equations[:, 3] <= 1e-9))
        jl.append("| %s | %s | %s | %s | %.3f | %s |" % (c, lab, " / ".join("%.3f" % v for v in V.max(0) - V.min(0)),
                                                   " / ".join("%.3f" % v for v in princ(V)), vol(V) ** (1 / 3), gin))
jl += ["", "Outer polytope = intersection of the 42 supporting half-spaces (contains the joint region). Hull of maximisers"
       " (A, B): every point has a completion (convex set). C hull: only its vertices are proven feasible (set not convex);"
       " computed for 21.png only (the run was stopped)."]
open(os.path.join(HERE, "summary_table.md"), "a", encoding="utf-8").write("\n".join(jl) + "\n")
print("\n".join(jl))


def panel(ax, e, keys, a, b):
    for key, col, al in keys:
        if key not in e:
            continue
        q = e[key][:, [a, b]] - e["gt"][[a, b]]
        hv = ConvexHull(q).vertices
        ax.add_patch(Polygon(q[hv], closed=True, facecolor=col, alpha=al, edgecolor=col, linewidth=1.2))
        if key == "C_pts":
            ax.plot(q[:, 0], q[:, 1], ".", color=col, ms=4)
    ax.plot(0, 0, "o", color=INK, ms=5, zorder=5)
    d = e["cm"][[a, b]] - e["gt"][[a, b]]
    ax.plot(d[0], d[1], "D", mfc=SURF, mec=INK, mew=1.2, ms=5, zorder=6)
    ax.set_xlabel("%s − GT" % "xyz"[a]); ax.set_ylabel("%s − GT" % "xyz"[b])
    ax.set_aspect("equal", adjustable="datalim"); ax.autoscale_view()


pairs = [(0, 1), (0, 2), (1, 2)]
mk = [Line2D([], [], marker="o", ls="", color=INK, ms=5), Line2D([], [], marker="D", ls="", mfc=SURF, mec=INK, mew=1.2, ms=5)]
for fn, keys, legs, title in (
        ("joint_center_fixed.png", [("B_out", C_CM, 0.25), ("A_out", C_GT, 0.45)],
         [LAB["B"] + ": outer polytope", LAB["A"] + ": outer polytope"],
         "Joint center region with rotations fixed: COLMAP's vs GT rotations (scene units, relative to GT)"),
        ("joint_center_compare.png", [("C_out", C_OUT, 0.2), ("C_pts", C_IN, 0.6), ("B_out", C_CM, 0.8)],
         ["C rotations unknown ±2°: outer polytope", "C: hull of checked feasible centers (21.png)",
          LAB["B"] + ": outer polytope"],
         "Joint center region: rotations unknown vs fixed at COLMAP's (scene units, relative to GT)")):
    fig, axs = plt.subplots(len(reg), 3, figsize=(10.5, 3.3 * len(reg)))
    for row, (c, e) in zip(axs, reg.items()):
        for ax, (a, b) in zip(row, pairs):
            panel(ax, e, keys, a, b)
        row[0].set_title("camera %s" % c, loc="left", color=INK, fontsize=10)
    fig.legend([Line2D([], [], color=col, lw=7, alpha=max(al, 0.35)) for _, col, al in keys] + mk,
               legs + ["ground truth", "COLMAP"], loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3,
               frameon=False, fontsize=9)
    fig.suptitle(title, color=INK, y=0.995, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(HERE, fn), dpi=200); plt.close(fig)
print("written: summary_table.md/.png, widths_along_spiral.png, gt_position.png, joint_center_fixed.png, joint_center_compare.png")
