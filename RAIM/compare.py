"""RAIM against the other methods on both scenes -> results/comparison.md, results/comparison.json, figures/*.png.
Reads existing results only (read-only). The chair's McCormick files are on origin/main and are read with `git show`.
    python compare.py"""
import json, glob, os, subprocess
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(H); R = os.path.join(H, "results")
os.makedirs(os.path.join(H, "figures"), exist_ok=True)
one = lambda p: json.load(open(glob.glob(os.path.join(ROOT, p))[0]))
git = lambda p: json.loads(subprocess.run(["git", "-C", ROOT, "show", "origin/main:" + p], capture_output=True, check=True).stdout)
LS, CS = "lego_work/out_lego_spiral30/", "chair/chair_spiral30/set_results/"
UNIT = {n: json.load(open(R + "/%s_joint_relaxed.json" % n))["scene_unit"] for n in ("lego", "chair")}


def boxes(C, rot=None):                                      # {name: lo, hi, gt} -> widths (29, 3), centre inside
    return np.array([np.subtract(c["hi"], c["lo"]) for c in C.values()]), [bool(c["gt_inside"]) for c in C.values()], rot


def mcc(J):
    return boxes(J["cameras"], [c["gt_rot_inside"] for c in J["cameras"].values()])


def slue(J):
    c = [r for r in J["cameras"].values() if "gt_inside" in r]
    return 2 * np.array([r["centre_half"] for r in c]), [r["gt_centre_inside"] for r in c], None, [r["gt_inside"] for r in c]


def raim(f):
    C = json.load(open(R + "/" + f))["cameras"].values()
    if any(c["pl"] is None for c in C):
        return None
    return 2 * np.array([c["pl"][:3] for c in C]), [c["gt_centre_inside"] for c in C], [c["gt_rot_inside"] for c in C]


def rot_json(J):
    return boxes(J["centre_ranges"], [r["gt_inside"] for r in J["rotation_ranges"].values()])


def chair_fixed():
    X = one(CS + "colmapR_rotbox2deg_mult_eps3/inner_mult_eps3.json")["ranges"]
    G = one(CS + "colmapR_rotbox2deg_mult_eps3/*_rot.json")["centre_ranges"]
    W, ok = [], []
    for n, g in G.items():
        b = {q: X[n][q]["fixed_R"] for q in "xyz" if n in X and q in X[n]}
        W.append([b[q][1] - b[q][0] if q in b else 0 for q in "xyz"])
        ok.append(all(b[q][0] - 1e-9 <= g["gt"]["xyz".index(q)] <= b[q][1] + 1e-9 for q in b))
    return np.array(W), ok, None


M = {"lego": [("Rotations fixed (exact LP)", boxes(one(LS + "fixedR/*cams.json")["centre_ranges"])),
              ("±2° linearised LP", rot_json(one(LS + "rot/*cams_rot.json"))),
              ("±2° McCormick", mcc(one(LS + "mccormick/rot2_depth50.json"))),
              ("±1° McCormick", mcc(one(LS + "mccormick/rot1_depth50.json"))),
              ("SLUE (points exact)", slue(one(LS + "slue/colmap_order2.json")))],
     "chair": [("Rotations fixed (exact LP)", chair_fixed()),
               ("±2° linearised LP", rot_json(one(CS + "colmapR_rotbox2deg_mult_eps3/*_rot.json"))),
               ("±2° McCormick", mcc(git(CS + "mccormick_joint/rot2_depth50.json"))),
               ("±1° McCormick", mcc(git(CS + "mccormick_joint/rot1_depth50.json"))),
               ("SLUE (points exact)", slue(json.load(open(R + "/slue_chair_spiral30.json"))))]}
for n in M:
    for mode, lab in (("pnp", "RAIM, as in the paper (points exact)"), ("joint", "RAIM, joint (our extension)")):
        M[n].append((lab, raim("%s_%s_relaxed.json" % (n, mode))))

T, md = {}, ["# Camera sets: RAIM against the other methods", "",
             "Width = widest side of a camera's centre box, median over cameras, scene units (cameras are 4.03 from the object)."
             " GT = ground truth, evaluation only. RAIM: I_REQ 1e-3, C_REQ 1e-3, P_KP 1e-6.", "",
             "| method | LEGO width | LEGO centre in | LEGO rotation in | chair width | chair centre in | chair rotation in |", "|---|---|---|---|---|---|---|"]
for q, (lab, _) in enumerate(M["lego"]):
    row = [lab]
    for n in ("lego", "chair"):
        v = M[n][q][1]; w = float(UNIT[n] * np.median(v[0].max(1)))
        T.setdefault(n, {})[lab] = dict(width=w, centre=int(sum(v[1])), n=len(v[1]), rotation=None if v[2] is None else int(sum(v[2])))
        row += ["%.3f" % w, "%d / %d" % (sum(v[1]), len(v[1])), "-" if v[2] is None else "%d / %d" % (sum(v[2]), len(v[2]))]
    md.append("| " + " | ".join(row) + " |")
md += ["", "SLUE's full pose (centre and rotation together) is inside for %s (LEGO) and %s (chair) solved cameras." % tuple(
    "%d / %d" % (sum(M[n][4][1][3]), len(M[n][4][1][3])) for n in ("lego", "chair")), ""]

md += ["## RAIM settings", "", "| scene | version | setting | width | centre in | rotation in | largest error / PL |", "|---|---|---|---|---|---|---|"]
SET = {"paper": "paper: I 1e-5, C 1e-5, P_KP 1e-4", "relaxed": "I 1e-3, C 1e-3, P_KP 1e-6", "strict": "I 1e-5, C 1e-5, P_KP 1e-7"}
for n in ("lego", "chair"):
    for mode in ("pnp", "joint"):
        for s in SET:
            v = raim("%s_%s_%s.json" % (n, mode, s))
            if v is None:
                md.append("| %s | %s | %s | unavailable | - | - | - |" % (n, mode, SET[s])); continue
            C = json.load(open(R + "/%s_%s_%s.json" % (n, mode, s)))["cameras"].values()
            x = max(e / p for c in C for e, p in zip(c["err"], c["pl"]) if p > 0)
            T[n]["%s_%s_max_err_over_pl" % (mode, s)] = x
            md.append("| %s | %s | %s | %.3f | %d / 29 | %d / 29 | %.1f |" % (n, mode, SET[s], UNIT[n] * np.median(v[0].max(1)), sum(v[1]), sum(v[2]), x))

md += ["", "## 3D points (500, seed 0)", "", "| scene | method | box diagonal (median) | triangulated GT in | depth-map GT in | no finite bound |", "|---|---|---|---|---|---|"]
PF = {"lego": (LS + "fixedR/*cams.json", LS + "rot/*cams_rot.json", LS + "points_gt.json"),
      "chair": (CS + "points500/points500_fixedR.json", CS + "points500/points500_rot.json", CS + "points500/points_gt.json")}
for n in ("lego", "chair"):
    G = one(PF[n][2]); P = json.load(open(R + "/%s_joint_relaxed.json" % n))["points"]
    S = {"rotations fixed": one(PF[n][0])["point_ranges"], "±2° linearised": one(PF[n][1])["point_ranges"],
         "RAIM joint": {k: dict(lo=np.subtract(v["colmap"], v["pl"]), hi=np.add(v["colmap"], v["pl"])) for k, v in P.items()}}
    assert set(P) == set(G) == set(S["rotations fixed"])
    for lab, B in S.items():
        d = np.array([UNIT[n] * np.linalg.norm(np.subtract(B[k]["hi"], B[k]["lo"])) for k in G])
        c = {g: [bool(np.all((np.array(G[k][g]) >= np.array(B[k]["lo"]) - 1e-9) & (np.array(G[k][g]) <= np.array(B[k]["hi"]) + 1e-9))) for k in G if G[k][g]] for g in ("tri", "depth")}
        T[n]["points " + lab] = dict(diag=float(np.median(d)), tri=sum(c["tri"]), depth=sum(c["depth"]), n_depth=len(c["depth"]), infinite=int((~np.isfinite(d)).sum()))
        md.append("| %s | %s | %.3f | %d / %d | %d / %d | %d |" % (n, lab, np.median(d), sum(c["tri"]), len(c["tri"]), sum(c["depth"]), len(c["depth"]), (~np.isfinite(d)).sum()))
open(R + "/comparison.md", "w").write("\n".join(md) + "\n"); json.dump(T, open(R + "/comparison.json", "w"), indent=1); print("\n".join(md))

# ------------------------------------------------------------------ figures
INK, INK2, GRID, SURF, BLUE, ORANGE, GREY = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6", "#eb6834", "#a9a8a2"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(12, 3.7), sharey=True, sharex=True)
for ax, n in zip(axs, ("lego", "chair")):
    for y, (lab, v) in enumerate(M[n]):
        t = T[n][lab]; full = t["centre"] == t["n"] == 29 and t["rotation"] in (None, 29)
        ax.axhline(y, color=GRID, lw=.6, zorder=1)
        ax.scatter(t["width"], y, s=85, color=BLUE if full else ORANGE, marker="o" if full else "X", zorder=3)
        txt = "centre %d/%d" % (t["centre"], t["n"]) + ("" if t["rotation"] is None else ", rot. %d/29" % t["rotation"])
        if lab.startswith("SLUE"):
            txt += ", pose %d/%d" % (sum(v[3]), len(v[3]))
        right = t["width"] > 0.6                              # label on the left of wide sets
        ax.text(t["width"] * (0.78 if right else 1.28), y, txt, va="center", ha="right" if right else "left", fontsize=9, color=INK)
    ax.set_yticks(range(len(M[n]))); ax.set_yticklabels([l for l, _ in M[n]]); ax.set_xscale("log"); ax.set_xlim(0.007, 5); ax.grid(axis="x", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.set_title({"lego": "LEGO", "chair": "Chair"}[n], loc="left", color=INK); ax.set_xlabel("width of the camera-centre box (scene units, log scale)")
axs[0].invert_yaxis()
fig.legend([Line2D([], [], marker="o", ls="", color=BLUE, ms=8), Line2D([], [], marker="X", ls="", color=ORANGE, ms=8)],
           ["every true camera inside", "misses some true centres, rotations or poses"], loc="lower center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(H + "/figures/comparison.png", dpi=200); plt.close(fig)

fig, axs = plt.subplots(1, 4, figsize=(13, 3.5))
for q, (n, part, f) in enumerate((("lego", "centre", slice(0, 3)), ("lego", "rotation", slice(3, 6)), ("chair", "centre", slice(0, 3)), ("chair", "rotation", slice(3, 6)))):
    C = json.load(open(R + "/%s_joint_relaxed.json" % n))["cameras"].values(); u = UNIT[n] if part == "centre" else np.degrees(1)
    e, p = (u * np.concatenate([np.array(c[k])[f] for c in C]) for k in ("err", "pl")); k = p > 0; e, p = e[k], p[k]; ax = axs[q]
    lim = (min(e[e > 0].min(), p.min()) * .7, max(e.max(), p.max()) * 1.5); lim = (max(lim[0], lim[1] / 1e3), lim[1])
    ax.plot(lim, lim, color=INK2, lw=1); ax.scatter(p, np.maximum(e, lim[0]), s=16, color=np.where(e > p, ORANGE, BLUE), lw=0)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(p.min() * .7, p.max() * 1.5); ax.set_ylim(*lim)
    un = "scene units" if part == "centre" else "deg"
    ax.set_xlabel("protection level (%s)" % un); ax.set_ylabel("true error (%s)" % un)
    ax.set_title("%s, %s: %d of %d above" % ({"lego": "LEGO", "chair": "Chair"}[n], part, (e > p).sum(), len(e)), loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(H + "/figures/joint_error_vs_pl.png", dpi=200); plt.close(fig)
