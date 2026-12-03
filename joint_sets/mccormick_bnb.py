"""Unknown rotations with McCormick envelopes and branch and bound (instead of the linearisation + slack of
known_rotation.rot_slack).

Model. R_i = R_hat_i Exp(delta_i), delta_i in a box (the +-2 deg rotation box: an assumption, user input). A window
row of detection (i, k) at the true rotation is  g Exp(delta_i) v <= h,  v = X_k - C_i, g = n R_hat_i (unit row).
Exactly,
    g Exp(delta) v = g v + sum_{b != c} g.(e_b x e_c) delta_b v_c + g (Exp(delta) - I - [delta]x) v .
  - the bilinear products p_bc = delta_b v_c (6 per (camera, point) pair) are new LP variables, each relaxed by its
    McCormick envelope (4 linear rows) over delta_b in [dL, dU] and v_c in [vL, vU];
  - the remainder is bounded by (th - sin th + 1 - cos th) max|v| (th = max |delta| over the box; second order),
    added to the right-hand side.
Every (C, X, delta) satisfying the true rows satisfies the relaxed rows -> outer sets (under the same assumptions).

Bounds needed by McCormick:
  delta : the rotation box (from the --rot json, rotation_bounds.py, +-2 deg)
  v     : v_c in [XL_c - CU_c, XU_c - CL_c] from boxes of X_k and C_i that are themselves outer bounds:
          start  C_i box = the centre ranges of the linearised run (--centres, known_rotation.py --rot output),
                 X_k box = X_hat_k +- D_track[k] (the radius used by the linearised run, from the --rot json);
          then tightened (bound tightening): per track, min / max of X_k over its own rows (McCormick), and per
          camera, min / max of C_i and delta_i over its own rows; repeated --rounds times (decoupled LPs: small).
Branch and bound (--bnb-cams): for a camera's centre coordinate, best-first B&B over that camera's rotation box
(bisect the axis whose McCormick gap is largest at the LP solution); the bound after --bnb-nodes nodes is the max
over the open leaves (valid at any time; infeasible leaves are pruned).
GT (evaluation only) is used to report containment.

    python mccormick_bnb.py --scene <chair_spiral30> --model "<...>/COLMAP results exhaustive" --scheme mult --eps 3 \
        --rot <rotation_bounds.json> --centres <..._30cams_rot.json> --procs 8 --bnb-cams 21.png 28.png 13.png 7.png 2.png
"""
import os
import json
import time
import argparse
import numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from geom import Scene, registration_order, run_name
from colmap_io import read_model
from known_rotation import detection_rows

INF = float("inf")
T = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]                 # products delta_b v_c, b != c
CROSS = np.array([np.cross(np.eye(3)[b], np.eye(3)[c]) for b, c in T])  # g.(e_b x e_c) = (G @ CROSS.T)[:, t]


def rem_coef(lo, hi):
    th = float(np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi))))
    return th - np.sin(th) + 1 - np.cos(th)


class Rows:
    def __init__(self):
        self.ri, self.cj, self.v, self.b = [], [], [], []

    def add(self, cols, vals, rhs):
        r = len(self.b)
        self.ri += [r] * len(cols)
        self.cj += list(cols)
        self.v += list(vals)
        self.b.append(rhs)

    def matrix(self, n):
        return coo_matrix((self.v, (self.ri, self.cj)), shape=(len(self.b), n)).tocsr(), np.array(self.b)


def pair_rows(R, G, h, cX, cC, cD, cP, xbox, cbox, dbox):
    """rows of one (camera, point) pair. cC / cD / cP None for the gauge camera (C = 0, rotation fixed).
    xbox, cbox, dbox = (lo, hi) arrays. Returns False if the pair was left out (unbounded v)."""
    if cD is None:
        for g, hr in zip(G, h):
            R.add(cX, g, hr)
        return True
    vlo, vhi = xbox[0] - cbox[1], xbox[1] - cbox[0]
    if not (np.all(np.isfinite(vlo)) and np.all(np.isfinite(vhi))):
        return False                                       # no bound on X - C: dropping rows keeps an outer set
    vmax = float(np.linalg.norm(np.maximum(np.abs(vlo), np.abs(vhi))))
    rem = rem_coef(*dbox) * vmax
    coef = G @ CROSS.T
    for g, hr, cf in zip(G, h, coef):
        R.add(list(cX) + list(cC) + list(cP), list(g) + list(-g) + list(cf), hr + rem)
    dlo, dhi = dbox
    for t, (b, c) in enumerate(T):
        dL, dU, vL, vU = dlo[b], dhi[b], vlo[c], vhi[c]
        P, D, X, C = cP[t], cD[b], cX[c], cC[c]
        # p >= dL v + vL d - dL vL ;  p >= dU v + vU d - dU vU ;  p <= dU v + vL d - dU vL ;  p <= dL v + vU d - dL vU
        R.add([P, X, C, D], [-1, dL, -dL, vL], dL * vL)
        R.add([P, X, C, D], [-1, dU, -dU, vU], dU * vU)
        R.add([P, X, C, D], [1, -dU, dU, -vL], -dU * vL)
        R.add([P, X, C, D], [1, -dL, dL, -vU], -dL * vU)
    return True


def fin(v):
    return None if v is None or not np.isfinite(v) else float(v)


def bnds_of(lo, hi):
    return [(fin(l), fin(u)) for l, u in zip(lo, hi)]


def solve(c, A, b, bnds):
    r = linprog(c, A_ub=A, b_ub=b, bounds=bnds, method="highs")
    return r


# ------------------------------------------------------------------------------- decoupled LPs (workers)
_W = {}


def _init(data):
    _W.update(data)


def track_lp(k):
    """box of X_k over its own rows; viewing cameras' C, delta in their boxes."""
    W = _W
    bn = bnds_of(*W["xbox"][k])
    R = Rows()
    cX = [0, 1, 2]
    for i in W["views"][k]:
        G, h = W["rows"][(i, k)]
        if i == W["i1"]:
            pair_rows(R, G, h, cX, None, None, None, None, None, None)
            continue
        m = len(bn)
        cC, cD, cP = [m, m + 1, m + 2], [m + 3, m + 4, m + 5], list(range(m + 6, m + 12))
        bn += bnds_of(*W["cbox"][i]) + bnds_of(*W["dbox"][i]) + [(None, None)] * 6
        pair_rows(R, G, h, cX, cC, cD, cP, W["xbox"][k], W["cbox"][i], W["dbox"][i])
    if not R.b:
        return k, W["xbox"][k], True
    A, b = R.matrix(len(bn))
    lo, hi = W["xbox"][k][0].copy(), W["xbox"][k][1].copy()
    for d in range(3):
        for sg in (1, -1):
            c = np.zeros(len(bn))
            c[d] = sg
            r = solve(c, A, b, bn)
            if r.status == 2:
                return k, None, False                      # infeasible: the assumptions are violated for this track
            if r.status == 0:
                if sg == 1:
                    lo[d] = max(lo[d], r.fun)
                else:
                    hi[d] = min(hi[d], -r.fun)
    return k, (lo, hi), True


def camera_model(i, dbox):
    """LP of camera i's own rows: variables C_i (0:3), delta_i (3:6), then per track X_k (3) and products (6)."""
    W = _W
    bn = bnds_of(*W["cbox"][i]) + bnds_of(*dbox)
    R = Rows()
    cC, cD = [0, 1, 2], [3, 4, 5]
    prods = []
    for k in W["tracks_of"][i]:
        m = len(bn)
        cX, cP = [m, m + 1, m + 2], list(range(m + 3, m + 9))
        bn += bnds_of(*W["xbox"][k]) + [(None, None)] * 6
        G, h = W["rows"][(i, k)]
        if pair_rows(R, G, h, cX, cC, cD, cP, W["xbox"][k], W["cbox"][i], dbox):
            prods.append((cX, cP))
    A, b = R.matrix(len(bn))
    return A, b, bn, prods


def camera_lp(i):
    """box of C_i and of delta_i over camera i's own rows (McCormick, no branching)."""
    W = _W
    A, b, bn, _ = camera_model(i, W["dbox"][i])
    out = []
    for j in range(6):
        cur = (W["cbox"][i] if j < 3 else W["dbox"][i])
        lo_, hi_ = cur[0][j % 3], cur[1][j % 3]
        if lo_ == hi_:                                      # gauge coordinate
            out.append((lo_, hi_))
            continue
        res = []
        for sg in (1, -1):
            c = np.zeros(len(bn))
            c[j] = sg
            r = solve(c, A, b, bn)
            if r.status == 2:
                return i, None, None, False
            res.append(sg * r.fun if r.status == 0 else (lo_ if sg == 1 else hi_))
        out.append((max(lo_, res[0]), min(hi_, res[1])))
    lo, hi = np.array(out).T
    return i, (lo[:3], hi[:3]), (lo[3:], hi[3:]), True


def bnb(task):
    """best-first B&B over camera i's rotation box for sense * C_i[d] (sense +1: max)."""
    i, d, sense, budget = task
    W = _W
    t0 = time.time()

    def node(dbox):
        A, b, bn, prods = camera_model(i, dbox)
        c = np.zeros(len(bn))
        c[d] = -sense
        r = solve(c, A, b, bn)
        if r.status == 2:
            return None
        if r.status != 0:
            return (INF, None)
        x = r.x
        gap = np.zeros(3)                                    # McCormick gap per rotation axis at the solution
        for cX, cP in prods:
            v = x[cX] - x[0:3]
            for t, (bb, cc) in enumerate(T):
                gap[bb] += abs(x[cP[t]] - x[3 + bb] * v[cc])
        return (-r.fun, gap)

    root = W["dbox"][i]
    leaves = []
    v = node(root)
    n = 1
    if v is not None:
        leaves.append((v[0], v[1], root))
    while leaves and n < budget:
        leaves.sort(key=lambda z: -z[0])
        val, gap, box = leaves.pop(0)
        if gap is None:
            leaves.append((val, gap, box))
            break
        ax = int(np.argmax(gap * (box[1] - box[0])))
        mid = 0.5 * (box[0][ax] + box[1][ax])
        for half in ((box[0], np.where(np.arange(3) == ax, mid, box[1])),
                     (np.where(np.arange(3) == ax, mid, box[0]), box[1])):
            r = node(half)
            n += 1
            if r is not None:
                leaves.append((min(r[0], val), r[1], half))      # a child cannot exceed its parent
    bound = max(z[0] for z in leaves) if leaves else -INF
    return i, d, sense, sense * bound if leaves else None, n, time.time() - t0


# ------------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-cams", type=int, default=30)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--scheme", default="mult", choices=["fixed", "mult", "add", "lev"])
    ap.add_argument("--rot", required=True, help="rotation_bounds.py json (rotation box, D_track)")
    ap.add_argument("--centres", required=True, help="known_rotation.py --rot output (outer centre ranges)")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--bnb-cams", nargs="*", default=[])
    ap.add_argument("--bnb-nodes", type=int, default=16)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default="mccormick_bnb.json")
    a = ap.parse_args()
    T0 = time.time()
    _, imgs, _ = read_model(a.model)
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    name = {i: sc.imgs[i].name for i in cams}
    by_name = {v: k for k, v in name.items()}
    J = json.load(open(a.rot))
    CR = json.load(open(a.centres))["centre_ranges"]
    i1 = cams[0]
    cnt = {}
    for i in cams:
        for k in sc.det[i]:
            cnt[k] = cnt.get(k, 0) + 1
    L = sorted(k for k, c in cnt.items() if c >= 2)
    views = {k: [i for i in cams if k in sc.det[i]] for k in L}
    tracks_of = {i: [k for k in L if k in sc.det[i]] for i in cams}
    rows = {(i, k): detection_rows(sc, i, k, a.eps, a.scheme, 1e-3) for k in L for i in views[k]}
    dbox = {by_name[nm]: (np.array(r["lo"]), np.array(r["hi"])) for nm, r in J["cameras"].items() if nm in by_name}
    cbox = {i: (np.array(CR[name[i]]["lo"]), np.array(CR[name[i]]["hi"])) for i in cams[1:]}
    Dt = {int(k): (v if v is not None else INF) for k, v in J["D_track"].items()}
    xbox = {k: (sc.point(k) - Dt.get(k, INF), sc.point(k) + Dt.get(k, INF)) for k in L}
    cbox0 = {i: (cbox[i][0].copy(), cbox[i][1].copy()) for i in cbox}
    print("%d cameras, %d points, %d pairs; start: centre width median %.3f (gauge), point box width median %.3f"
          % (len(cams), len(L), len(rows), np.median([np.max(c[1] - c[0]) for c in cbox.values()]),
             np.median([np.max(x[1] - x[0]) for x in xbox.values()])), flush=True)
    gt = sc.load_gt()
    gp, _ = sc.gt_in_gauge(gt, cams, [])
    from scipy.spatial.transform import Rotation
    dgt = {i: Rotation.from_matrix(sc.pose(i)[0].T @ gp[i][0]).as_rotvec() for i in cams[1:]}
    inside = lambda v, bx: bool(np.all((v >= bx[0] - 1e-9) & (v <= bx[1] + 1e-9)))

    data = dict(i1=i1, views=views, tracks_of=tracks_of, rows=rows)
    for rd in range(1, a.rounds + 1):
        t = time.time()
        data.update(xbox=xbox, cbox=cbox, dbox=dbox)
        with Pool(a.procs, initializer=_init, initargs=(data,)) as p:
            bad = 0
            for k, bx, ok in p.imap_unordered(track_lp, L, chunksize=32):
                if ok:
                    xbox[k] = bx
                else:
                    bad += 1
        data.update(xbox=xbox)
        with Pool(a.procs, initializer=_init, initargs=(data,)) as p:
            badc = 0
            for i, cb, db, ok in p.imap_unordered(camera_lp, cams[1:]):
                if ok:
                    cbox[i], dbox[i] = cb, db
                else:
                    badc += 1
        w = np.array([np.max(cbox[i][1] - cbox[i][0]) for i in cams[1:]])
        print("round %d (%.0fs): point box width median %.3f; centre width median %.3f (max over axes, gauge); "
              "infeasible tracks %d, cameras %d; GT centre inside %d / %d, GT rotation inside %d / %d"
              % (rd, time.time() - t, np.median([np.max(x[1] - x[0]) for x in xbox.values()]), np.median(w), bad, badc,
                 sum(inside(gp[i][1], cbox[i]) for i in cams[1:]), len(cams) - 1,
                 sum(inside(dgt[i], dbox[i]) for i in cams[1:]), len(cams) - 1), flush=True)

    res = {}
    if a.bnb_cams:
        data.update(xbox=xbox, cbox=cbox, dbox=dbox)
        tasks = [(by_name[nm], d, sg, a.bnb_nodes) for nm in a.bnb_cams for d in range(3) for sg in (1, -1)
                 if cbox[by_name[nm]][0][d] < cbox[by_name[nm]][1][d]]
        t = time.time()
        bb = {i: (cbox[i][0].copy(), cbox[i][1].copy()) for i in (by_name[nm] for nm in a.bnb_cams)}
        with Pool(a.procs, initializer=_init, initargs=(data,)) as p:
            for i, d, sg, v, n, dt in p.imap_unordered(bnb, tasks):
                if v is not None:
                    if sg == 1:
                        bb[i][1][d] = min(bb[i][1][d], v)
                    else:
                        bb[i][0][d] = max(bb[i][0][d], v)
                print("  B&B %s %s %s: %s (%d nodes, %.0fs)" % (name[i], "xyz"[d], "max" if sg == 1 else "min",
                                                             "%.4f" % v if v is not None else "n/a", n, dt), flush=True)
        for i, bx in bb.items():
            res[name[i]] = dict(lo=bx[0].tolist(), hi=bx[1].tolist(), gt_inside=inside(gp[i][1], bx))
        print("B&B (%.0fs): GT inside %d / %d" % (time.time() - t, sum(r["gt_inside"] for r in res.values()), len(res)))

    out = dict(args=vars(a), seconds=round(time.time() - T0), cameras={})
    for i in cams[1:]:
        out["cameras"][name[i]] = dict(
            linearised=dict(lo=cbox0[i][0].tolist(), hi=cbox0[i][1].tolist(), gt_inside=inside(gp[i][1], cbox0[i])),
            mccormick=dict(lo=cbox[i][0].tolist(), hi=cbox[i][1].tolist(), gt_inside=inside(gp[i][1], cbox[i])),
            rotation=dict(lo=dbox[i][0].tolist(), hi=dbox[i][1].tolist(), gt=dgt[i].tolist(), gt_inside=inside(dgt[i], dbox[i])),
            gt=gp[i][1].tolist(), colmap=sc.pose(i)[1].tolist(), bnb=res.get(name[i]))
    out["point_box_width_median"] = float(np.median([np.max(x[1] - x[0]) for x in xbox.values()]))
    json.dump(out, open(a.out, "w"), indent=1)
    print("-> %s (%ds)" % (a.out, out["seconds"]))


if __name__ == "__main__":
    main()
