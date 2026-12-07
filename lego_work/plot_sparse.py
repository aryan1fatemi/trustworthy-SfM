"""COLMAP sparse model of a scene: 3D points (coloured by their RGB) and camera centres, in COLMAP's frame.

    python plot_sparse.py lego_spiral30
Writes figures/sparse_<scene>.png."""
import os, sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
scene = sys.argv[1] if len(sys.argv) > 1 else "lego_spiral30"
M = os.path.join(HERE, scene, "COLMAP results fixedK")

P, rgb = [], []
for l in open(os.path.join(M, "points3D.txt")):
    if l.startswith("#"):
        continue
    t = l.split()
    P.append([float(v) for v in t[1:4]]); rgb.append([int(v) / 255 for v in t[4:7]])
P, rgb = np.array(P), np.array(rgb)

C, names = [], []
lines = [l for l in open(os.path.join(M, "images.txt")) if not l.startswith("#")]
for l in lines[::2]:                                   # image line, then its 2D-points line
    t = l.split()
    q, tv = np.array(t[1:5], float), np.array(t[5:8], float)
    R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()   # COLMAP qw qx qy qz, world -> camera
    C.append(-R.T @ tv); names.append(t[9])
C = np.array(C)
order = np.argsort([int(n.split(".")[0]) for n in names])
C, names = C[order], [names[i] for i in order]

# robust view limits: drop the few far-away points for the axes only
lo, hi = np.percentile(P, [0.5, 99.5], axis=0)
lo, hi = np.minimum(lo, C.min(0)) - 0.2, np.maximum(hi, C.max(0)) + 0.2   # all cameras in view
fig = plt.figure(figsize=(12, 6))
for k, (el, az) in enumerate([(20, -60), (-60, -90)]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ax.scatter(*P.T, c=rgb, s=1.5, depthshade=False)
    ax.plot(*C.T, "-", color="tab:blue", linewidth=0.8)
    ax.scatter(*C.T, color="tab:blue", s=14)
    for i in (0, len(C) - 1):
        ax.text(*C[i], " " + names[i], fontsize=8)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.view_init(elev=el, azim=az)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
fig.suptitle("%s: COLMAP sparse model, %d points, %d cameras (COLMAP's own frame)" % (scene, len(P), len(C)),
             fontsize=11)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
out = os.path.join(HERE, "figures", "sparse_%s.png" % scene)
fig.savefig(out, dpi=150, bbox_inches="tight")
print("->", out)
