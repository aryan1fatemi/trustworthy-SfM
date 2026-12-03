"""Flowchart: branch and bound over rotation sub-boxes for the outer set. Writes bnb_flowchart.png."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2 = "#0b0b0b", "#52514e"
BOX, DEC, END, BAD = "#dcebfa", "#ffe9dd", "#dff2e3", "#f3f2ef"
EDGE_B, EDGE_D, EDGE_E = "#2a78d6", "#eb6834", "#2e9e4a"

fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.set_aspect("equal"); ax.axis("off")
fig.patch.set_facecolor("white")
FS = 16


def box(x, y, w, h, txt, fc, ec):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=fc, ec=ec, lw=2))
    ax.text(x, y, txt, ha="center", va="center", fontsize=FS, color=INK)


def diamond(x, y, w, h, txt):
    ax.add_patch(Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], fc=DEC, ec=EDGE_D, lw=2))
    ax.text(x, y, txt, ha="center", va="center", fontsize=FS, color=INK)


def arrow(p, q, label=None, lp=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=20, color=INK2, lw=1.8,
                                 connectionstyle="arc3,rad=%s" % rad))
    if label:
        ax.text(*lp, label, fontsize=FS - 1, color=INK2, ha="center", va="center", fontweight="bold")


Y = 4.4
box(1.4, Y, 2.4, 1.2, "rotation box\n±2° per axis", BOX, EDGE_B)
box(4.3, Y, 2.4, 1.2, "split into\nsub-boxes", BOX, EDGE_B)
box(7.4, Y, 2.8, 1.2, "linearized LP\n+ certified slack\n(per sub-box)", BOX, EDGE_B)
diamond(10.9, Y, 2.6, 1.6, "feasible?")
box(10.9, 1.4, 2.6, 1.0, "discard", BAD, INK2)
diamond(7.4, 1.4, 3.0, 1.7, "sub-box\nwidth ≤ θ$_{min}$?")
box(3.0, 1.4, 3.6, 1.2, "outer set =\nunion of sub-box\nsolutions", END, EDGE_E)

arrow((2.6, Y), (3.1, Y))
arrow((5.5, Y), (6.0, Y))
arrow((8.8, Y), (9.6, Y))
arrow((10.9, Y - 0.8), (10.9, 1.9), "no", (11.25, 2.7))
arrow((9.6, Y - 0.25), (8.4, 1.95), "yes", (9.25, 3.0))
arrow((6.0, 1.4), (4.8, 1.4), "yes", (5.4, 1.75))
arrow((6.6, 1.95), (4.6, Y - 0.6), "no:\nsplit again", (5.2, 2.8), rad=-0.15)

fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
fig.savefig(os.path.join(HERE, "bnb_flowchart.png"), dpi=220)
print("-> bnb_flowchart.png")
