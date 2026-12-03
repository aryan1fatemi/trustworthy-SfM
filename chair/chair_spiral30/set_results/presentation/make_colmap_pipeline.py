"""Poster diagram of the COLMAP pipeline on chair spiral 30. Run in this folder:  python make_colmap_pipeline.py
  input images  ->  feature matching (real verified matches from database_exhaustive.db)  ->  reconstruction
Writes: colmap_pipeline.png (600 dpi), colmap_pipeline.pdf"""
import os, sqlite3, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.collections import LineCollection
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
IMG = os.path.join(ROOT, "images")

INPUTS = [1, 15, 23]          # three well-separated views
PAIR = (22, 24)               # pair shown in the matching panel
N_LINES = 90                  # matches drawn (subsampled from all verified inliers)
CROP = (60, 60, 760, 760)     # trim the white margin of the 800x800 renders
INK, INK2, MUTED, FRAME, ACCENT = "#0b0b0b", "#52514e", "#8a8984", "#c9c8c3", "#2a78d6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "pdf.fonttype": 42})


def load(i):
    return np.asarray(Image.open(os.path.join(IMG, f"{i}.png")).convert("RGB").crop(CROP))


def verified_matches(a, b):
    """Inlier keypoint coordinates (pixels, original image frame) of the verified pair (a.png, b.png)."""
    db = sqlite3.connect("file:" + os.path.join(ROOT, "database_exhaustive.db").replace("\\", "/") + "?mode=ro", uri=True)
    ids = {n: i for i, n in db.execute("select image_id, name from images")}
    ia, ib = ids[f"{a}.png"], ids[f"{b}.png"]
    swap = ia > ib
    i1, i2 = (ib, ia) if swap else (ia, ib)
    r, c, blob = db.execute("select rows, cols, data from two_view_geometries where pair_id=?",
                            (i1 * 2147483647 + i2,)).fetchone()
    m = np.frombuffer(blob, np.uint32).reshape(r, c)
    if swap:
        m = m[:, ::-1]
    kp = {}
    for i in (ia, ib):
        r, c, blob = db.execute("select rows, cols, data from keypoints where image_id=?", (i,)).fetchone()
        kp[i] = np.frombuffer(blob, np.float32).reshape(r, c)[:, :2]
    n_pairs = db.execute("select count(*) from two_view_geometries where rows>0").fetchone()[0]
    return kp[ia][m[:, 0]], kp[ib][m[:, 1]], n_pairs


def n_points():
    for line in open(os.path.join(ROOT, "COLMAP results exhaustive", "points3D.txt")):
        if "Number of points" in line:
            return int(line.split(":")[1].split(",")[0])


# ---- layout (inches) ----
T, GAP = 2.05, 0.12                     # input thumbnail size / spacing
M = 2.35                                # matching thumbnail size
MGAP = 0.5                              # gap between the two matched images
recon = Image.open(os.path.join(HERE, "output-colmap.png")).convert("RGBA")
bg = Image.new("RGBA", recon.size, "white"); bg.alpha_composite(recon)
recon = np.asarray(bg.convert("RGB"))[4:-4, 4:-12]   # drop the screenshot's grey window edge
RH = 2.75; RW = RH * recon.shape[1] / recon.shape[0]
ARW = 0.95                              # width reserved for each arrow
x1 = 0.0
w1 = 3 * T + 2 * GAP + 0.45             # + room for the ellipsis
x2 = x1 + w1 + ARW
w2 = 2 * M + MGAP
x3 = x2 + w2 + ARW
W = x3 + RW
YC = 1.9                                # vertical centre of the image row
H = 4.25

fig = plt.figure(figsize=(W + 0.3, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-0.15, W + 0.15); ax.set_ylim(0, H); ax.axis("off")


def place(img, x, y, w, h, frame=True):
    ax.imshow(img, extent=(x, x + w, y, y + h), zorder=1, interpolation="lanczos")
    if frame:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=FRAME, lw=0.8, zorder=2))


def heading(x, w, num, title, sub):
    ax.text(x + w / 2, H - 0.42, f"{num}  {title}", ha="center", va="center", fontsize=17, fontweight="bold", color=INK)
    ax.text(x + w / 2, 0.3, sub, ha="center", va="center", fontsize=12.5, color=INK2)


def arrow(xa, xb):
    ax.add_patch(FancyArrowPatch((xa + 0.2, YC), (xb - 0.2, YC), arrowstyle="-|>", mutation_scale=26,
                                 lw=2.4, color=INK2, zorder=3))


# 1. input images
for k, i in enumerate(INPUTS):
    place(load(i), x1 + k * (T + GAP), YC - T / 2, T, T)
ax.text(x1 + 3 * T + 2 * GAP + 0.24, YC, "…", ha="center", va="center", fontsize=24, color=MUTED)
heading(x1, w1, "1", "Input images", "30 views of the scene, camera poses unknown")

# 2. feature matching
pa, pb, n_pairs = verified_matches(*PAIR)
ya, yb = YC - M / 2, YC - M / 2
xa, xb = x2, x2 + M + MGAP
place(load(PAIR[0]), xa, ya, M, M); place(load(PAIR[1]), xb, yb, M, M)
s = M / (CROP[2] - CROP[0])
to_fig = lambda p, x0, y0: np.c_[x0 + (p[:, 0] - CROP[0]) * s, y0 + M - (p[:, 1] - CROP[1]) * s]
A, B = to_fig(pa, xa, ya), to_fig(pb, xb, yb)
sel = np.random.default_rng(0).choice(len(A), min(N_LINES, len(A)), replace=False)
ax.add_collection(LineCollection(np.stack([A[sel], B[sel]], 1), colors=ACCENT, lw=0.7, alpha=0.6, zorder=4))
for P in (A[sel], B[sel]):
    ax.scatter(P[:, 0], P[:, 1], s=7, color=ACCENT, ec="white", lw=0.3, zorder=5)
heading(x2, w2, "2", "Feature matching", f"SIFT keypoints matched and verified across image pairs")

# 3. reconstruction
place(recon, x3, YC - RH / 2, RW, RH, frame=False)
heading(x3, RW, "3", "Sparse reconstruction", f"30 camera poses and {n_points():,} 3D points")

arrow(x1 + w1, x2); arrow(x2 + w2, x3)

for ext, kw in (("png", {"dpi": 600}), ("pdf", {})):
    fig.savefig(os.path.join(HERE, f"colmap_pipeline.{ext}"), facecolor="white", **kw)
print(f"pair {PAIR}: {len(A)} verified matches ({len(sel)} drawn); {n_pairs} verified pairs; {n_points()} points")
