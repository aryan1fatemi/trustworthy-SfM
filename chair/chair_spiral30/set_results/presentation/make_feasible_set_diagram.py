"""Poster diagrams of the feasible set of one landmark. Run in this folder:  python make_feasible_set_diagram.py
Each detection y_ik with its +-eps pixel window defines a pyramid from the camera centre; the landmark's feasible
set is the intersection of the pyramids.
  feasible_set_schematic.(png|pdf)   line drawing, synthetic cameras
  feasible_set_chair.(png|pdf)       real COLMAP cameras, images, detections and point cloud (chair spiral 30);
                                     eps is enlarged (EPS_CHAIR px) so the windows and the set are visible"""
import os, numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
COL = os.path.join(ROOT, "COLMAP results exhaustive")
INK, INK2, FRAME, RED = "#0b0b0b", "#52514e", "#8a8984", "#a32a2a"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "mathtext.fontset": "cm", "pdf.fonttype": 42})

VIEWS_CHAIR = [17, 21, 25]     # images shown (must all observe POINT_ID)
POINT_ID = 6858                # COLMAP landmark whose feasible set is drawn
EPS_CHAIR = 40.0               # px, enlarged for visibility (the experiments use ~3 px)
PLANE_DEPTH = 1.7             # distance of the drawn image planes from the camera centres (scene units)


# ---------------------------------------------------------------- geometry
def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Cam:
    def __init__(s, R, t, f, w, h, y, eps, img=None):
        s.R, s.t, s.f, s.w, s.h, s.y, s.eps, s.img = R, np.asarray(t, float), f, w, h, np.asarray(y, float), eps, img
        s.C = -R.T @ s.t

    def ray(s, u, v, z):       # world point at depth z on the ray through pixel (u, v)
        return s.C + z * (s.R.T @ np.array([(u - s.w / 2) / s.f, (v - s.h / 2) / s.f, 1.0]))

    def depth(s, X):
        return (s.R @ X + s.t)[2]

    def proj(s, X):
        p = s.R @ X + s.t
        return s.f * p[:2] / p[2] + [s.w / 2, s.h / 2]

    def window(s, z):          # the 4 corners of the eps-window, at depth z
        (u, v), e = s.y, s.eps
        return np.array([s.ray(u + a * e, v + b * e, z) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])

    def halfspaces(s):         # rows [a, b]:  a.X + b <= 0  <=>  |proj(X) - y|_inf <= eps  (depth > 0)
        out = []
        for ax_, c, y in ((0, s.w / 2, s.y[0]), (1, s.h / 2, s.y[1])):
            for sg in (1, -1):
                a = np.zeros(3); a[ax_] = sg * s.f; a[2] = sg * (c - y) - s.eps
                out.append(np.r_[s.R.T @ a, a @ s.t])
        return np.array(out)


def feasible_polytope(cams, X0, eye):
    hs = HalfspaceIntersection(np.vstack([c.halfspaces() for c in cams]), X0)
    V = hs.intersections
    hull = ConvexHull(V)
    edges = {}                 # keep only real edges (between non-coplanar facets)
    for simp, eq in zip(hull.simplices, hull.equations):
        front = eq[:3] @ eye + eq[3] > 0                       # facet faces the viewer
        for i in range(3):
            edges.setdefault(tuple(sorted((simp[i], simp[(i + 1) % 3]))), []).append((eq[:3], front))
    E = [k for k, n in edges.items() if n[0][0] @ n[1][0] < 1 - 1e-6 and (n[0][1] or n[1][1])]
    return V, E


def look_at(eye, target, up):
    z = target - eye; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(x, z)
    f = lambda P: _persp((np.atleast_2d(P) - eye) @ np.c_[x, y, z])
    f.eye = eye
    return f


def _persp(q):
    return np.c_[q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]]


def homography(src, dst):      # 8 PIL coefficients mapping dst (canvas px) -> src (image px)
    A = []
    for (x, y), (X, Y) in zip(dst, src):
        A += [[x, y, 1, 0, 0, 0, -X * x, -X * y], [0, 0, 0, x, y, 1, -Y * x, -Y * y]]
    return np.linalg.solve(np.array(A, float), np.asarray(src, float).ravel())


# ---------------------------------------------------------------- drawing
def draw(cams, X, view, out, cloud=None, labels=None, eps_label=None, width_in=9.0, ppi=450, pad=0.04):
    V, E = feasible_polytope(cams, X, view.eye)
    zs = [c.depth(X) for c in cams]
    quads = [np.array([c.ray(u, v, c.pd) for u, v in ((0, 0), (c.w, 0), (c.w, c.h), (0, c.h))]) for c in cams]
    pts = [view(q) for q in quads] + [view(np.array([c.C for c in cams])), view(V)]
    if cloud is not None:
        pts.append(view(cloud[0]))
    lo, hi = np.vstack(pts).min(0), np.vstack(pts).max(0)
    m = pad * (hi - lo).max(); lo, hi = lo - m, hi + m
    fig = plt.figure(figsize=(width_in, width_in * (hi[1] - lo[1]) / (hi[0] - lo[0])))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.axis("off")
    lw = width_in / 9.0

    if cloud is not None:
        p = view(cloud[0])
        ax.scatter(p[:, 0], p[:, 1], s=3.0 * lw, c=cloud[1], lw=0, zorder=1, rasterized=True)

    # pyramids: faint faces, then the image planes, then edges on top
    for c, z in zip(cams, zs):
        far = view(c.window(1.06 * z)); a = view(c.C)[0]
        for i in range(4):
            ax.add_patch(Polygon([a, far[i], far[(i + 1) % 4]], fc=RED, ec="none", alpha=0.045, zorder=2))

    S = width_in * ppi / (hi[0] - lo[0])                       # canvas px per unit
    size = (int(round((hi[0] - lo[0]) * S)), int(round((hi[1] - lo[1]) * S)))
    to_px = lambda p: np.c_[(p[:, 0] - lo[0]) * S, (hi[1] - p[:, 1]) * S]
    for c, q in zip(cams, quads):
        q2 = view(q)
        if c.img is not None:
            warped = c.img.convert("RGBA").transform(
                size, Image.PERSPECTIVE, homography([(0, 0), (c.w, 0), (c.w, c.h), (0, c.h)], to_px(q2)), Image.BICUBIC)
            ax.imshow(warped, extent=(lo[0], hi[0], lo[1], hi[1]), zorder=3, interpolation="lanczos")
            ax.add_patch(Polygon(q2, fc="none", ec=FRAME, lw=1.0 * lw, zorder=4, joinstyle="round"))
        else:
            ax.add_patch(Polygon(q2, fc="white", ec=INK, lw=1.6 * lw, zorder=4, joinstyle="round", alpha=0.92))
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])

    for c, z in zip(cams, zs):
        a = view(c.C)[0]; far = view(c.window(1.06 * z)); win = view(c.window(c.pd))
        ax.add_collection(LineCollection([[a, f] for f in far], colors=RED, lw=1.0 * lw, zorder=6, capstyle="round"))
        ax.add_patch(Polygon(win, fc=RED, alpha=0.12, ec="none", zorder=6))
        ax.add_patch(Polygon(win, fc="none", ec=RED, lw=1.5 * lw, zorder=7, joinstyle="round"))
        d = view(c.ray(*c.y, c.pd))[0]
        ax.scatter(*d, s=16 * lw, color=INK, zorder=8, lw=0)
        ax.scatter(*a, s=30 * lw, color=INK, zorder=8, lw=0)

    # feasible set
    v2 = view(V)
    ax.add_patch(Polygon(v2[ConvexHull(v2).vertices], fc="#e9e7e2", ec="none", alpha=0.85, zorder=9))
    ax.add_collection(LineCollection([[v2[i], v2[j]] for i, j in E], colors=INK, lw=1.2 * lw, zorder=10, capstyle="round"))
    ax.scatter(*view(X)[0], s=22 * lw, color=RED, zorder=11, lw=0)

    for c, q, (txt, corner, off) in zip(cams, quads, labels):
        q2 = view(q)                                           # corner index, or "b" = below the lowest corner
        anchor = q2[np.argmin(q2[:, 1])] if corner == "b" else q2[corner]
        ax.annotate(txt, anchor, xytext=off, textcoords="offset points", fontsize=15 * lw, color=INK,
                    ha="center", va="center", zorder=12)
    if eps_label is not None:
        i, off = eps_label
        win = view(cams[i].window(cams[i].pd))
        ax.annotate(r"$\varepsilon$", win[[1, 2]].mean(0),
                    xytext=off, textcoords="offset points", fontsize=22 * lw, color=RED, ha="center", va="center",
                    zorder=12, arrowprops=dict(arrowstyle="-", color=RED, lw=0.9 * lw, shrinkA=1, shrinkB=1))
    for ext, kw in (("png", {"dpi": 600}), ("pdf", {"dpi": 600})):
        fig.savefig(os.path.join(HERE, f"{out}.{ext}"), facecolor="white", **kw)
    plt.close(fig)


# ---------------------------------------------------------------- 1. schematic
def schematic():
    X = np.array([0.0, 0.0, 0.0])
    rng = np.random.default_rng(3)
    cams = []
    for az, el, aim in ((44, -14, (-0.6, -0.4, -0.2)), (0, -34, (-0.3, -0.6, 0.3)), (-44, -18, (0.5, -0.5, 0.2))):
        a, e = np.radians(az), np.radians(el)
        C = 6.0 * np.array([np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
        z = np.array(aim) - C; z /= np.linalg.norm(z)
        x = np.cross([0, -1.0, 0], z); x /= np.linalg.norm(x)  # image y axis points down
        R = np.array([x, np.cross(z, x), z])
        c = Cam(R, -R @ C, 1000.0, 800, 600, (0, 0), 55.0)
        c.y = c.proj(X) + rng.uniform(-0.45, 0.45, 2) * c.eps   # detection = true projection + bounded error
        c.pd = 2.6
        cams.append(c)
    view = look_at(np.array([-1.5, 5.0, -19.0]), np.array([0.0, -1.3, 0.0]), np.array([0, 1.0, 0]))
    draw(cams, X, view, "feasible_set_schematic",
         labels=[("Image 1", 0, (-38, 4)), ("Image 2", 2, (-36, -15)), ("Image 3", 1, (38, 4))], eps_label=(1, (34, 6)))


# ---------------------------------------------------------------- 2. chair
def chair():
    f, w, h = None, None, None
    for l in open(os.path.join(COL, "cameras.txt")):
        if not l.startswith("#"):
            s = l.split(); w, h, f = int(s[2]), int(s[3]), float(s[4])
    L = [l for l in open(os.path.join(COL, "images.txt")) if not l.startswith("#")]
    info = {}
    for a, b in zip(L[0::2], L[1::2]):
        s = a.split()
        info[int(s[0])] = (int(s[9].split(".")[0]), q2R(list(map(float, s[1:5]))), np.array(s[5:8], float),
                           np.array(b.split(), float).reshape(-1, 3))
    by_name = {v[0]: k for k, v in info.items()}
    P, rgb, track = [], [], None
    for l in open(os.path.join(COL, "points3D.txt")):
        if l.startswith("#"):
            continue
        s = l.split(); P.append(s[1:4]); rgb.append(s[4:7])
        if int(s[0]) == POINT_ID:
            X = np.array(s[1:4], float); track = dict(zip(map(int, s[8::2]), map(int, s[9::2])))
    P, rgb = np.array(P, float), np.array(rgb, float) / 255
    cams = []
    for n in VIEWS_CHAIR:
        _, R, t, p2 = info[by_name[n]]
        c = Cam(R, t, f, w, h, p2[track[by_name[n]], :2], EPS_CHAIR, Image.open(os.path.join(ROOT, "images", f"{n}.png")))
        c.pd = PLANE_DEPTH
        cams.append(c)
    up = np.mean([v[1].T @ [0, -1.0, 0] for v in info.values()], 0); up /= np.linalg.norm(up)
    Cm = np.mean([c.C for c in cams], 0)
    back = Cm - X; back /= np.linalg.norm(back)
    side = np.cross(up, back); side /= np.linalg.norm(side)
    eye = X + 14.0 * back + 12.0 * up + 1.5 * side
    view = look_at(eye, 0.5 * (X + Cm), up)
    keep = np.all(np.abs(P - np.median(P, 0)) < 2.2, 1)       # drop a few far outliers
    order = np.argsort(-((P[keep] - eye) ** 2).sum(1))
    draw(cams, X, view, "feasible_set_chair", cloud=(P[keep][order], rgb[keep][order]),
         labels=[("Image 1", "b", (0, -14)), ("Image 2", 3, (0, -14)), ("Image 3", 3, (0, -14))], eps_label=(1, (30, 8)))


if __name__ == "__main__":
    schematic()
    chair()
