"""Poster table: containment of the ground truth, rotations fixed at COLMAP's vs unknown (+-2 deg), windows
max(3, 1.5 r). Writes containment_table.png."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, RULE, HEAD = "#0b0b0b", "#52514e", "#c9c8c3", "#eef3fa"
cols = ["rotations", "median center\nwidth", "cameras\ncontainment", "points\ncontainment"]
rows = [["fixed at COLMAP", "0.185", "28 / 29", "500 / 500"],
        ["unknown (±2°)", "1.786", "29 / 29", "500 / 500"]]
xs = [0.02, 0.40, 0.63, 0.86]                     # column centers (first column left-aligned)

fig, ax = plt.subplots(figsize=(11, 2.9))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.patch.set_facecolor("white")
ax.add_patch(plt.Rectangle((0, 0.62), 1, 0.36, color=HEAD, lw=0))
for j, c in enumerate(cols):
    ax.text(xs[j] if j else xs[0], 0.80, c, ha="left" if j == 0 else "center", va="center",
            fontsize=19, fontweight="bold", color=INK)
for i, r in enumerate(rows):
    y = 0.45 - 0.29 * i
    for j, v in enumerate(r):
        ax.text(xs[j], y, v, ha="left" if j == 0 else "center", va="center", fontsize=20, color=INK)
for y, lw in ((0.98, 2), (0.62, 1.5), (0.305, 0.8), (0.02, 2)):
    ax.plot([0, 1], [y, y], color=INK if lw > 1 else RULE, lw=lw)
fig.text(0.01, 0.0, "500 randomly sampled 3D points; widths in scene units (cameras about 4 units from the object).",
         fontsize=14, color=INK2, ha="left", va="bottom")
fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.12)
fig.savefig(os.path.join(HERE, "containment_table.png"), dpi=250)
print("-> containment_table.png")
