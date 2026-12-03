"""Diagram of the reprojection window: camera, image plane, 3D point, and a magnified view of the image around the
detection y_ik showing the square window of half-width eps_ik and COLMAP's projection (u, v) with the residual r_ik.
Writes window_diagram.png."""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRAY = "#0b0b0b", "#52514e", "#b9b8b3"
RED, GREEN, BLUE, ORANGE, PLANE = "#d03b2e", "#2e9e4a", "#2a78d6", "#eb6834", "#dcebfa"

fig, ax = plt.subplots(figsize=(12, 7.2))
ax.set_xlim(0, 16); ax.set_ylim(0, 9.8); ax.set_aspect("equal"); ax.axis("off")
fig.patch.set_facecolor("white")


def arrow(p, q, col, lw=2.2, style="-|>", ms=14, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=col, lw=lw, **kw))


def frame(o, dx, dy, dz, names, sub):
    for d, c, n in zip((dx, dy, dz), (RED, GREEN, BLUE), names):
        q = (o[0] + d[0], o[1] + d[1])
        arrow(o, q, c)
        ax.text(q[0] + 0.12 * np.sign(d[0] + 1e-9), q[1] + 0.15 * np.sign(d[1] + 1e-9), "$\\mathbf{%s}_{%s}$" % (n, sub),
                color=c, fontsize=15, ha="center", va="center")


# camera (simple shapes, lens pointing at the scene; the lens tip is the camera center)
C = np.array([2.0, 2.2])
_X0 = np.array([12.5, 6.2])
_a = np.arctan2(*(_X0 - C)[::-1])
_R = np.array([[np.cos(_a), -np.sin(_a)], [np.sin(_a), np.cos(_a)]])


def cam_poly(pts, **kw):
    ax.add_patch(Polygon(C + np.array(pts) @ _R.T, closed=True, **kw))


BODY, DARK = "#c9c8c3", "#3a3936"
cam_poly([[-1.7, -0.45], [-0.45, -0.45], [-0.45, 0.45], [-1.7, 0.45]], facecolor=BODY, ec=DARK, lw=1.5, zorder=7)
cam_poly([[-1.45, 0.45], [-1.0, 0.45], [-1.05, 0.68], [-1.4, 0.68]], facecolor=BODY, ec=DARK, lw=1.5, zorder=7)
cam_poly([[-0.45, -0.28], [0.0, -0.4], [0.0, 0.4], [-0.45, 0.28]], facecolor=DARK, ec=DARK, lw=1.5, zorder=7)
ax.add_patch(Circle(C + _R @ [-1.15, 0.0], 0.22, facecolor="white", ec=DARK, lw=1.5, zorder=8))
ax.add_patch(Circle(C + _R @ [-1.15, 0.0], 0.09, facecolor=DARK, zorder=9))
ax.text(C[0] - 1.0, C[1] - 1.2, "camera $i$", fontsize=13, color=INK, ha="center", va="top")

# image plane
plane = np.array([[5.0, 3.2], [7.6, 2.3], [7.6, 5.5], [5.0, 6.4]])
ax.add_patch(Polygon(plane, closed=True, facecolor=PLANE, edgecolor=INK, lw=1.5))
ax.text(7.7, 2.2, "image $i$", fontsize=13, color=INK, ha="left", va="center")
for p in [(5.5, 3.2), (6.9, 3.8), (5.6, 4.9), (7.1, 5.4), (6.0, 5.6), (7.2, 4.5)]:
    ax.add_patch(Circle(p, 0.07, color=GRAY))

# 3D points
X = np.array([12.5, 6.2])
rng = np.random.default_rng(3)
for p in rng.uniform([10.9, 5.1], [14.6, 7.6], (13, 2)):
    if np.linalg.norm(p - X) > 0.5:
        ax.add_patch(Circle(p, 0.09, color=GRAY))
ax.add_patch(Circle(X, 0.14, color=ORANGE, zorder=5))
ax.text(X[0] + 0.25, X[1] + 0.3, "$X_k$", fontsize=15, color=INK)

# world frame
W = np.array([13.4, 3.9])
frame(W, (1.1, 0.0), (0.7, 0.55), (0, 1.0), "XYZ", "w")
ax.text(W[0] + 0.5, W[1] - 0.45, "world frame", fontsize=12, color=INK2, ha="center")

# ray through the detection
t = (6.3 - C[0]) / (X[0] - C[0])
y = C + t * (X - C)
ax.plot([C[0], y[0]], [C[1], y[1]], color=INK, lw=1.4, ls="--")
ax.plot([y[0], X[0]], [y[1], X[1]], color=INK, lw=1.4, ls="--", alpha=0.6)
ax.add_patch(Circle(y, 0.08, color=INK, zorder=6))

# pose arrow
arrow((W[0] + 0.3, W[1] - 0.8), (C[0] + 0.3, C[1] - 0.9), RED, lw=1.6, ms=16, connectionstyle="arc3,rad=-0.25")
ax.text(9.2, 0.55, "pose $(R_i,\\ t_i)$", fontsize=13, color=RED, ha="center")

# magnified region
s = 0.22
ax.add_patch(Rectangle(y - s, 2 * s, 2 * s, fill=False, ec=INK, lw=1.2))
L, B, Wd = 0.5, 5.2, 4.2                      # inset: left, bottom, size
for a, b in ((y + [-s, s], (L + Wd, B + Wd)), (y + [-s, -s], (L + Wd, B))):
    ax.plot([a[0], b[0]], [a[1], b[1]], color=INK2, lw=0.8, ls=":")
ax.add_patch(Rectangle((L, B), Wd, Wd, facecolor=PLANE, ec=INK, lw=1.5, zorder=3))
ctr = np.array([L + Wd / 2, B + Wd / 2]); e = 1.35
ax.add_patch(Rectangle(ctr - e, 2 * e, 2 * e, facecolor="#ffe9dd", ec=ORANGE, lw=2.2, zorder=4))
uv = ctr + [0.7, 0.55]
arrow(ctr, uv, INK, lw=1.6, ms=12, zorder=6, shrinkA=4, shrinkB=6)
ax.add_patch(Circle(ctr, 0.09, color=INK, zorder=7))
ax.add_patch(Circle(uv, 0.1, facecolor="white", ec=BLUE, lw=2.2, zorder=7))
ax.text(ctr[0] - 0.15, ctr[1] - 0.25, "$y_{ik}$", fontsize=15, color=INK, ha="right", va="top", zorder=8)
ax.text(uv[0] - 0.05, uv[1] + 0.22, "$(u, v)$", fontsize=14, color=BLUE, ha="center", va="bottom", zorder=8)
ax.text((ctr[0] + uv[0]) / 2 + 0.05, (ctr[1] + uv[1]) / 2 - 0.12, "$r_{ik}$", fontsize=14, color=INK,
        ha="left", va="top", zorder=8)
yb = ctr[1] - e - 0.0
arrow((ctr[0], ctr[1] - 0.75), (ctr[0] + e, ctr[1] - 0.75), ORANGE, lw=1.6, style="<|-|>", ms=10, zorder=6)
ax.text(ctr[0] + e / 2, ctr[1] - 0.68, "$\\varepsilon_{ik}$", fontsize=15, color=ORANGE, ha="center", va="bottom",
        zorder=8)
ax.text(L, B + Wd + 0.12, "image $i$, magnified", fontsize=12, color=INK2, ha="left", va="bottom")


fig.savefig(os.path.join(HERE, "window_diagram.png"), dpi=200, bbox_inches="tight")
print("-> window_diagram.png")
