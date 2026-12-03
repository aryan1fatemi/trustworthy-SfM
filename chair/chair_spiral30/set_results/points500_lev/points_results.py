"""500-point boxes (server run run_points_pose30.sh steps 1-2), evaluated against two ground truths on the laptop.
Run in this folder:  python points_results.py
  points500_rot.json     rotations unknown, |delta_a| <= 2 deg (outer box, guaranteed under the assumptions)
  points500_fixedR.json  rotations fixed at COLMAP's (exact range at those rotations, not guaranteed)
Ground truth for a point (camera 22's frame, gauge scale, scene units after x S):
  depth  GT depth map at each detection, lifted with the GT camera, median over views (geom.gt_in_gauge)
  tri    least-squares triangulation of the point's detections with the GT cameras (the point the windows refer to)
Writes points_summary.md, points_box_sizes.png, points_size_vs_views.png, points_gt_position.png, points_gt.json."""
import os, sys, json, numpy as np
sys.path.insert(0, r"C:\Users\fatem\COLMAP\nerf_synthetic\joint_sets")
from geom import Scene, registration_order
from colmap_io import read_model
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = r"C:\Users\fatem\COLMAP\nerf_synthetic\chair\chair_spiral30"
MODEL = os.path.join(SCENE, "COLMAP results exhaustive")
S = 1.169788407255108
C_ROT, C_FIX = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})
RUNS = {"rot": json.load(open(os.path.join(HERE, "points500_rot.json")))["point_ranges"],
        "fix": json.load(open(os.path.join(HERE, "points500_fixedR.json")))["point_ranges"]}
LAB = {"rot": "rotations unknown \u00b12\u00b0 (outer, guaranteed)", "fix": "rotations fixed at COLMAP's"}
pts = sorted(int(k) for k in RUNS["fix"])
assert sorted(int(k) for k in RUNS["rot"]) == pts

_, imgs, _ = read_model(MODEL)
cams = registration_order(SCENE, imgs, 30, MODEL)
sc = Scene(SCENE, MODEL, cams)
gt = sc.load_gt()
gp, Xd = sc.gt_in_gauge(gt, cams, pts)


def triangulate(k):
    """least squares on the normalised image plane with the GT cameras: linear start, then Gauss-Newton."""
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
    f = sc.f[cams[0]][0]
    err = max(max(abs(R[0] @ (X - C) / (R[2] @ (X - C)) - x[0]), abs(R[1] @ (X - C) / (R[2] @ (X - C)) - x[1]))
              for R, C, x in obs) * f
    return X, err


Xt, terr = {}, {}
for k in pts:
    Xt[k], terr[k] = triangulate(k)
json.dump({str(k): dict(depth=Xd[k].tolist() if k in Xd else None, tri=Xt[k].tolist(), tri_max_px=terr[k]) for k in pts},
          open(os.path.join(HERE, "points_gt.json"), "w"))

views = np.array([RUNS["fix"][str(k)]["views"] for k in pts])
colmap = np.array([RUNS["fix"][str(k)]["colmap"] for k in pts])
out = {}
for r, P in RUNS.items():
    lo = np.array([P[str(k)]["lo"] for k in pts]); hi = np.array([P[str(k)]["hi"] for k in pts])
    out[r] = dict(lo=lo, hi=hi, size=S * (hi - lo))


def inside(r, X):
    return np.all((X >= out[r]["lo"] - 1e-9) & (X <= out[r]["hi"] + 1e-9), 1)


Tt = np.array([Xt[k] for k in pts])
hasd = np.array([k in Xd for k in pts])
Td = np.array([Xd[k] if k in Xd else [np.nan] * 3 for k in pts])
md = ["# 500 random 3D points (seed 0), chair spiral 30 -- windows max(1, 1.5 r / (1 - 3/(2m)))", "",
      "Boxes from the joint LP (all cameras and all 5254 points unknown; windows max(1 px, 1.5 r / (1 - 3 / (2 m))) (scheme lev)). Sizes in scene units"
      " (cameras are 4.03 from the object; the object is about 2 units across). Axes: camera 22's frame (z = its"
      " viewing direction).", "",
      "| setup | size x | size y | size z | box diagonal | GT inside (triangulated) | GT inside (depth map) |",
      "|---|---|---|---|---|---|---|"]
for r in ("fix", "rot"):
    s = out[r]["size"]
    md.append("| %s | %.3f | %.3f | %.3f | %.3f | %d / %d | %d / %d |"
              % (LAB[r], *np.nanmedian(s, 0), np.nanmedian(np.linalg.norm(s, axis=1)), inside(r, Tt).sum(), len(pts),
                 inside(r, Td)[hasd].sum(), hasd.sum()))
ec_t = S * np.linalg.norm(colmap - Tt, axis=1); ec_d = S * np.linalg.norm(colmap - Td, axis=1)[hasd]
md += ["", "medians over the 500 points; ratio rotations unknown / fixed: %s (per axis)"
       % " / ".join("%.1f" % v for v in np.nanmedian(out["rot"]["size"] / out["fix"]["size"], 0)),
       "COLMAP's point error (for scale): %.4f vs triangulated GT, %.4f vs depth-map GT (median, scene units)."
       % (np.nanmedian(ec_t), np.nanmedian(ec_d)),
       "Triangulated GT: largest reprojection error over a point's detections, median %.2f px, 95th pct %.2f px"
       "." % (np.nanmedian(list(terr.values())), np.percentile(list(terr.values()), 95)),
       "Depth-map GT available for %d / %d points (depth discontinuity filter). Depth-map points differ from the"
       " triangulated ones by %.4f (median): the depth GT carries a small shared bias, so the triangulated GT is the"
       " relevant one for coverage." % (hasd.sum(), len(pts), np.nanmedian(S * np.linalg.norm(Td[hasd] - Tt[hasd], axis=1)))]
for r in ("rot", "fix"):
    miss = hasd & ~inside(r, Td)
    md.append("Depth-map GT outside the %s boxes: %d points; views %s; their depth-map point is %.2f-%.2f from the"
              " triangulated one (median over all points 0.004): a large gap means the depth lookup hit another"
              " surface or the detections are a wrong match; a small gap is a genuine miss of the set."
              % (LAB[r], miss.sum(), sorted(set(views[miss].tolist())),
                 S * np.linalg.norm(Td[miss] - Tt[miss], axis=1).min(), S * np.linalg.norm(Td[miss] - Tt[miss], axis=1).max()))
open(os.path.join(HERE, "points_summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))

# ---------------------------------------------------------------- box size histograms per axis (log)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for q, ax in enumerate(axs):
    allv = np.r_[out["fix"]["size"][:, q], out["rot"]["size"][:, q]]
    bins = np.logspace(np.log10(allv.min() * 0.9), np.log10(allv.max() * 1.1), 30)
    for r, col in (("fix", C_FIX), ("rot", C_ROT)):
        v = out[r]["size"][:, q]
        ax.hist(v, bins=bins, color=col, alpha=0.75, edgecolor=SURF, lw=1, label=LAB[r])
        ax.axvline(np.nanmedian(v), color=col, lw=2)
    ax.set_xscale("log"); ax.set_xlabel("box size %s (scene units)" % "xyz"[q])
    ax.set_title("%s%s" % ("xyz"[q], "  (camera 22's viewing direction)" if q == 2 else ""), loc="left", color=INK, fontsize=10)
axs[0].set_ylabel("points"); axs[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("3D point box sizes, 500 random points (vertical lines: medians)", color=INK, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "points_box_sizes.png"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------- size vs number of views
fig, ax = plt.subplots(figsize=(8, 3.8))
vs = np.unique(views)
for r, col, mk in (("fix", C_FIX, "^"), ("rot", C_ROT, "o")):
    d = S * np.linalg.norm(out[r]["hi"] - out[r]["lo"], axis=1)
    ax.scatter(views + (0.12 if r == "rot" else -0.12), d, s=8, color=col, alpha=0.35, lw=0)
    med = [np.nanmedian(d[views == v]) for v in vs]
    ax.plot(vs, med, color=col, marker=mk, ms=6, mec=SURF, lw=2, label=LAB[r] + " (median)")
ax.set_yscale("log"); ax.set_xlabel("number of cameras that see the point"); ax.set_ylabel("box diagonal (scene units)")
ax.set_xticks(vs)
ax.legend(frameon=False, fontsize=9)
ax.set_title("Point box size vs number of views", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "points_size_vs_views.png"), dpi=200); plt.close(fig)

# ---------------------------------------------------------------- GT position inside the boxes
fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
bins = np.linspace(-0.25, 1.25, 31)
for q, ax in enumerate(axs):
    for r, col in (("fix", C_FIX), ("rot", C_ROT)):
        p = (Tt[:, q] - out[r]["lo"][:, q]) / (out[r]["hi"][:, q] - out[r]["lo"][:, q])
        ax.hist(np.clip(p, -0.25, 1.25), bins=bins, histtype="step", lw=2, color=col, label=LAB[r])
    for v in (0, 1):
        ax.axvline(v, color=INK2, lw=1)
    ax.set_xlabel("relative position of the GT point in the %s range" % "xyz"[q])
axs[0].set_ylabel("points"); axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.suptitle("Where the true point (triangulated with the GT cameras) lies in each box (0 / 1 = box faces; clipped at \u00b10.25)",
             color=INK, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "points_gt_position.png"), dpi=200); plt.close(fig)
print("written: points_summary.md, points_box_sizes.png, points_size_vs_views.png, points_gt_position.png")
