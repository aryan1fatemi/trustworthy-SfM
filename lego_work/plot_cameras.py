"""Camera centres of two 30-view LEGO datasets (ground truth from transforms.json), side by side.

    python plot_cameras.py [lego30 lego_spiral30]

lego30        first 30 random hemisphere views of lego_canon (COLMAP registered 22 / 30, split into two models)
lego_spiral30 ordered spiral, azimuth step 12 deg, elevation 15 -> 60 deg (render_lego.py --path spiral)
Writes figures/cameras_<a>_vs_<b>.png."""
import os, sys, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sets = sys.argv[1:] or ["lego30", "lego_spiral30"]


def centres(scene):
    m = json.load(open(os.path.join(HERE, scene, "transforms.json")))
    return np.array([np.array(f["transform_matrix"])[:3, 3] for f in m["frames"]])


fig = plt.figure(figsize=(6 * len(sets), 6))
for k, s in enumerate(sets):
    C = centres(s)
    ax = fig.add_subplot(1, len(sets), k + 1, projection="3d")
    # hemisphere wireframe at the camera radius, for reference
    r = np.linalg.norm(C, axis=1).mean()
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 37), np.linspace(0, np.pi / 2, 10))
    ax.plot_wireframe(r * np.cos(u) * np.sin(v), r * np.sin(u) * np.sin(v), r * np.cos(v),
                      color="0.85", linewidth=0.4)
    ax.plot(C[:, 0], C[:, 1], C[:, 2], "-", color="tab:blue", linewidth=0.8, alpha=0.6)
    ax.scatter(C[:, 0], C[:, 1], C[:, 2], color="tab:blue", s=18)
    for i in (0, len(C) - 1):
        ax.text(*C[i], " %d" % (i + 1), fontsize=8)
    # viewing direction: every camera looks at the origin
    for c in C:
        d = -c / np.linalg.norm(c) * 0.6
        ax.plot([c[0], c[0] + d[0]], [c[1], c[1] + d[1]], [c[2], c[2] + d[2]], color="tab:orange", linewidth=0.8)
    ax.scatter([0], [0], [0], color="k", s=30, marker="s")
    elev = np.degrees(np.arcsin(C[:, 2] / np.linalg.norm(C, axis=1)))
    ax.set_title("%s: %d cameras, elevation %.0f-%.0f deg" % (s, len(C), elev.min(), elev.max()), fontsize=10)
    ax.set_box_aspect((1, 1, 0.5))
    ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(0, r)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.view_init(elev=25, azim=-60)
fig.suptitle("LEGO camera centres (ground truth, scene units; line = capture order, orange = viewing direction)",
             fontsize=11)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
out = os.path.join(HERE, "figures", "cameras_%s_vs_%s.png" % tuple(sets[:2])) if len(sets) > 1 else \
    os.path.join(HERE, "figures", "cameras_%s.png" % sets[0])
fig.savefig(out, dpi=150, bbox_inches="tight")
print("->", out)
