"""Joint McCormick LP (joint_sets/mccormick_lp.py) plus one limit on the scene's TOTAL error:

    sum over all detections of |e_u| + |e_v|  <=  B = limit x (the same sum for COLMAP's scene),   e = reprojection error (px).

The windows bound each error alone, so all of them may lean the same way; the total does not allow that.

Rows. With y = R_hat (X - C), q = Exp(d) y and x the detection: e_u q_3 / f = q_1 - x_1 q_3 = L_u(y, w) + rho, |rho| <= s_u y_3
(same split and remainder as the window rows). q_3 <= g y_3 <= g zu, so with a_u >= |e_u| (px) and K = g zu / f:
    +- L_u - s_u y_3 <= K a_u,  a_u >= 0         (same for v)
Every true scene within the limit satisfies them with a = |e|: outer bounds, given the inputs.

The limit couples all detections, so it is priced instead of added as a row: for every price l >= 0,
    max { c : rows, sum a <= B }  <=  l B + max { c - l sum a : rows }.
The right side keeps the block structure of the solver. Any l gives a valid bound; a search over l finds a good one, and
l = 0 is the LP without the limit. GT is used for evaluation only.

    python total_error_lp.py --scene lego_spiral30 --model "lego_spiral30/COLMAP results fixedK" --rot-deg 1 --depth 0.1 --limit 1.02 \
        --cams 14.png 3.png --out <file.json>
"""
import os
import sys
import json
import time
import argparse
import numpy as np
from multiprocessing import Pool
from scipy.spatial.transform import Rotation

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "joint_sets"))
import mccormick_lp as M  # noqa: E402
from geom import Scene, registration_order  # noqa: E402
from colmap_io import read_model  # noqa: E402

NW = 5                                                              # local unknowns per detection: w (3), a_u, a_v (scaled by K)


def error_rows(R, C, X, xn, f, e, db, depth):
    """6 rows over (X, C, d, w, a K) and K (2,)."""
    y1, y2, y3 = R
    zu = (1 + depth) * float(y3 @ (X - C))
    D = np.zeros(3) if db is None else db
    am, ap, bm, bp = xn[0] - e / f[0], xn[0] + e / f[0], xn[1] - e / f[1], xn[1] + e / f[1]
    r = M.rem(np.linalg.norm(D))
    A, B = max(abs(am), abs(ap)), max(abs(bm), abs(bp))
    N = np.sqrt(1 + A * A + B * B)
    e1, e2, e3 = D[1] + D[2] * B + r * N, D[2] * A + D[0] + r * N, D[0] * B + D[1] * A + r * N   # as in det_rows

    def ratio(lo, hi):
        c = [v / s for v in (lo, hi) for s in (1 - e3, 1 + e3)]
        return min(c), max(c)
    (aL, aU), (bL, bU) = ratio(am - e1, ap + e1), ratio(bm - e2, bp + e2)
    a0, ha, b0, hb = (aL + aU) / 2, (aU - aL) / 2, (bL + bU) / 2, (bU - bL) / 2
    Ny = np.sqrt(1 + max(abs(aL), abs(aU)) ** 2 + max(abs(bL), abs(bU)) ** 2)
    q3w, q3s = np.array([b0, -a0, 0]), D[0] * hb + D[1] * ha
    g = 1 + D[0] * max(abs(bL), abs(bU)) + D[1] * max(abs(aL), abs(aU)) + r * Ny                 # q_3 / y_3 at most
    rows = []
    for c, (yy, qw, qs, t) in enumerate(((y1, np.array([0, 1, -b0]), D[2] * hb, xn[0]), (y2, np.array([-1, 0, a0]), D[2] * ha, xn[1]))):
        s = qs + abs(t) * q3s + r * Ny * np.sqrt(1 + t * t)
        a = np.eye(2)[c]
        for sg in (1, -1):
            v = sg * (yy - t * y3) - s * y3
            rows.append(np.concatenate([v, -v, np.zeros(3), sg * (qw - t * q3w), -a]))
        rows.append(np.concatenate([np.zeros(12), -a]))
    return np.array(rows), g * zu / np.asarray(f, float)


class Problem(M.Problem):
    def __init__(self, sc, cams, eps, scheme, rotb, depth, min_views):
        super().__init__(sc, cams, eps, scheme, rotb, depth, min_views)
        pi = {k: m for m, k in enumerate(self.L)}
        G, K, P, tot = [], [], [], 0.0
        for i in cams:                                              # same loop as M.Problem, then the same (stable) sort
            R, C = sc.pose(i)
            for k in sc.det[i]:
                if k in pi:
                    q = R @ (sc.point(k) - C)
                    for xn, e in zip(sc.det[i][k], sc.eps_list(i, k, eps, scheme)):
                        g, kk = error_rows(R, C, sc.point(k), xn, sc.f[i], e, rotb[i] if i in self.ci else None, depth)
                        if i not in self.ci:
                            g[:, 3:9] = 0
                        G.append(g); K.append(kk); P.append(pi[k])
                        tot += float(np.abs(np.array(sc.f[i]) * (q[:2] / q[2] - xn)).sum())
        o = np.argsort(np.array(P), kind="stable")
        assert np.array_equal(np.array(P)[o], self.P)
        G, self.Kpx = np.array(G)[o], np.array(K)[o]
        b = np.zeros(G.shape[:2])
        m = self.Q == 0                                             # x of camera 2's centre is a constant
        b[m] -= G[m, :, 3] * sc.x2
        G[m, :, 3] = 0
        s = np.linalg.norm(G, axis=2)
        self.A = np.concatenate([np.concatenate([self.A, np.zeros(self.A.shape[:2] + (2,))], 2), G / s[..., None]], 1)
        self.b = np.concatenate([self.b, b / s], 1)
        self.AT = self.A.transpose(0, 2, 1).copy()
        self.total_colmap = tot

    def priced(self, oc, price, tol=1e-6, iters=100):
        """max oc.c - price x sum(a in px). M.Problem.maximise with an objective on the local unknowns.
        Returns dual value (upper bound), gap, dual residual, sum(a) at the solution."""
        ow = np.zeros((len(self.P), NW)); ow[:, 3:] = -price / self.Kpx
        ob = (oc, np.zeros((self.K, 3)), ow)
        x = (self.c0.copy(), self.X0.copy(), np.hstack([np.zeros((len(self.P), 3)), 3 * self.Kpx]))
        b, bb = self.b, np.stack([self.db, self.db], 2)
        u, ub = self.mul(*x)
        s, sb = np.maximum(b - u, 1e-5), np.maximum(bb - ub, 1e-5)
        n = s.size + sb.size
        y, yb = 1e-4 / s, 1e-4 / sb
        for it in range(iters):
            u, ub = self.mul(*x)
            rp, rpb = b - u - s, bb - ub - sb
            rd = [a - q for a, q in zip(ob, self.tmul(y, yb))]
            mu = (np.vdot(s, y) + np.vdot(sb, yb)) / n
            res = sum(np.abs(q).sum() for q in rd)
            if n * mu < tol and res < tol and np.abs(rp).max() < 1e-8:
                break
            solve = self.factor(y / s, yb / sb)

            def step(tc, tcb):
                h, hb = (tc - y * rp) / s, (tcb - yb * rpb) / sb
                dx = solve(*[a - q for a, q in zip(rd, self.tmul(h, hb))])
                v, vb = self.mul(*dx)
                ds, dsb = rp - v, rpb - vb
                return dx, ds, dsb, (tc - y * ds) / s, (tcb - yb * dsb) / sb

            def lim(z, dz):
                m = dz < 0
                return min(1.0, float((-z[m] / dz[m]).min())) if m.any() else 1.0
            dx, ds, dsb, dy, dyb = step(-s * y, -sb * yb)
            ap, ad = min(lim(s, ds), lim(sb, dsb)), min(lim(y, dy), lim(yb, dyb))
            ma = (np.vdot(s + ap * ds, y + ad * dy) + np.vdot(sb + ap * dsb, yb + ad * dyb)) / n
            t = mu * (ma / mu) ** 3
            dx, ds, dsb, dy, dyb = step(t - s * y - ds * dy, t - sb * yb - dsb * dyb)
            ap, ad = .995 * min(lim(s, ds), lim(sb, dsb)), .995 * min(lim(y, dy), lim(yb, dyb))
            x = tuple(p + ap * q for p, q in zip(x, dx))
            s, sb, y, yb = s + ap * ds, sb + ap * dsb, y + ad * dy, yb + ad * dyb
        dv = float(np.vdot(b, y) + np.vdot(bb, yb))
        pv = float(oc @ x[0] + np.vdot(ow, x[2]))
        return dict(value=dv, gap=dv - pv, dres=float(res), it=it, total=float((x[2][:, 3:] / self.Kpx).sum()))

    def bound(self, oc, B, solves=7):
        """smallest valid bound found over the price. Returns bound, bound without the limit, tries."""
        free = self.maximise_free(oc)
        tries = [(0.0, free["value"], free["total"], free["dres"])]
        lo, hi, l = None, None, abs(free["value"]) / B              # prices with total above / below B
        for _ in range(solves):
            r = self.priced(oc, l)
            tries.append((l, r["value"] + l * B, r["total"], r["dres"]))
            if r["total"] > B:
                lo = l
            else:
                hi = l
            l = np.sqrt(lo * hi) if lo and hi else l * 8 if hi is None else l / 8
        good = [t for t in tries if t[3] < 1e-4]
        return min(t[1] for t in good), free["value"], tries

    def maximise_free(self, oc):
        r = self.priced(oc, 1e-9)                                   # tiny price only keeps a bounded
        r["value"] += 1e-9 * r["total"]
        return r


_W = {}


def _init(p, B):
    _W.update(p=p, B=B)


def _task(t):
    j, sg = t
    c = np.zeros(_W["p"].nC); c[j] = sg
    t0 = time.time()
    v, free, tries = _W["p"].bound(c, _W["B"])
    return j, sg, v, free, tries, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-cams", type=int, default=30)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--scheme", default="mult")
    ap.add_argument("--rot-deg", type=float, default=1.0)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--min-views", type=int, default=3)
    ap.add_argument("--limit", type=float, default=1.02, help="largest total error, as a multiple of COLMAP's")
    ap.add_argument("--cams", nargs="*", default=None, help="image names (default all)")
    ap.add_argument("--dims", nargs="*", type=int, default=[0, 1, 2, 3, 4, 5], help="0-2 centre, 3-5 rotation")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T0 = time.time()
    imgs = read_model(a.model)[1]
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    p = Problem(sc, cams, a.eps, a.scheme, {i: np.radians([a.rot_deg] * 3) for i in cams[1:]}, a.depth, a.min_views)
    B = a.limit * p.total_colmap
    least = p.priced(np.zeros(p.nC), 1e-3)
    print("rot +-%g deg, depth +-%g%%: COLMAP total %.0f px, limit %.0f px, least total the LP can reach %.0f px (setup %.0fs)"
          % (a.rot_deg, 100 * a.depth, p.total_colmap, B, least["total"], time.time() - T0), flush=True)
    sel = [i for i in cams[1:] if not a.cams or sc.imgs[i].name in a.cams]
    tasks = [(6 * p.ci[i] + d, sg) for i in sel for d in a.dims for sg in (1, -1) if 6 * p.ci[i] + d != 0]
    res = {}
    with Pool(a.procs, initializer=_init, initargs=(p, B)) as pool:
        for j, sg, v, free, tries, sec in pool.imap_unordered(_task, tasks):
            res[j, sg] = dict(value=v, free=free, tries=tries, sec=sec)
    gt = sc.load_gt()
    gp = sc.gt_in_gauge(gt, cams, [])[0] if gt else {}
    out = dict(args=vars(a), total_colmap=p.total_colmap, least_total=least["total"], cameras={})
    for i in sel:
        nm, c = sc.imgs[i].name, {}
        true = np.r_[gp[i][1], Rotation.from_matrix(gp[i][0] @ sc.pose(i)[0].T).as_rotvec()] if gp else None
        for d in a.dims:
            j = 6 * p.ci[i] + d
            if j == 0:
                continue
            u = 180 / np.pi if d > 2 else 1.0
            lo, hi, flo, fhi = [u * v for v in (-res[j, -1]["value"], res[j, 1]["value"], -res[j, -1]["free"], res[j, 1]["free"])]
            c["C_x C_y C_z rot_x rot_y rot_z".split()[d]] = dict(
                lo=lo, hi=hi, free_lo=flo, free_hi=fhi, gt_inside=bool(lo - 1e-6 <= u * true[d] <= hi + 1e-6) if gp else None)
        out["cameras"][nm] = c
        print("  %7s " % nm + "  ".join("%s %.3f -> %.3f%s" % (k, v["free_hi"] - v["free_lo"], v["hi"] - v["lo"],
                                                           "" if v["gt_inside"] in (True, None) else " GT OUT") for k, v in c.items()), flush=True)
    out["lps"] = [dict(j=j, sg=sg, **r) for (j, sg), r in res.items()]
    for nm, ds in (("centre", "C"), ("rotation", "r")):
        q = [(v["hi"] - v["lo"]) / (v["free_hi"] - v["free_lo"]) for c in out["cameras"].values() for k, v in c.items() if k[0] == ds]
        if q:
            print("  %s width with the limit / without: median %.3f, min %.3f" % (nm, np.median(q), min(q)))
    json.dump(out, open(a.out, "w"), indent=1)
    print("  -> %s (%.0fs)" % (a.out, time.time() - T0))


if __name__ == "__main__":
    main()
