"""Joint McCormick LP: all camera centres, rotations and points unknown, every assumed bound enforced as a constraint.

Inputs (assumptions, all constraints of the LP):
  windows         eps_ik px per detection (--eps, --scheme, as in known_rotation.py)
  rotation bounds R_i = Exp(d_i) R_hat_i, |d_i| <= bound per axis, in camera axes (--rot-deg, or per camera --rot-json)
  depth range     depth of X_k in camera i (along COLMAP's optical axis) within (1 -+ depth) x COLMAP's depth

With y = R_hat_i (X_k - C_i) (linear in X, C) the camera coordinates are q = Exp(d) y = y + d x y + r, and a window face
is q_1 - a q_3 <= 0 (a = window edge; same for q_2). Steps, all proportional to the depth y_3:
  1. the window and the rotation bound give y_1/y_3 in al0 +- ha, y_2/y_3 in be0 +- hb (interval arithmetic), kept as rows;
  2. d_b y_1 = al0 w_b + d_b (y_1 - al0 y_3), last term at most bound_b ha y_3; same for y_2. Left: w_b = d_b y_3;
  3. the 3 products w_b are relaxed by their McCormick envelopes over (rotation bound) x (depth range);
  4. |r| <= (th - sin th + 1 - cos th) |y|, th = norm of the rotation bound.
So every scene satisfying the inputs satisfies the LP: ranges are outer bounds, given the inputs.
Gauge: first camera R = I, C = 0; x of the second camera's centre = +-1.

Solver: primal-dual interior point (Mehrotra); w, then X, are eliminated blockwise, leaving a 6 (n - 1) system.
The reported bound is the dual value; gap and dual residual are saved per LP. GT is used for evaluation only.

    python mccormick_lp.py --scene <scene> --model "<scene>/COLMAP results exhaustive" --scheme mult --rot-deg 1 --depth 0.5
"""
import os
import json
import time
import argparse
import numpy as np
from multiprocessing import Pool
from scipy.spatial.transform import Rotation

from geom import Scene, registration_order
from colmap_io import read_model


def rem(th):
    return th - np.sin(th) + 1 - np.cos(th)


def det_rows(R, C, X, xn, f, e, db, depth):
    """rows (22, 12) over (X, C, d, w), rhs 0 unless stated, of one detection; db None: rotation exactly R_hat."""
    y1, y2, y3 = R
    zh = float(y3 @ (X - C))
    zl, zu = (1 - depth) * zh, (1 + depth) * zh
    am, ap, bm, bp = xn[0] - e / f[0], xn[0] + e / f[0], xn[1] - e / f[1], xn[1] + e / f[1]
    fix = db is None
    D = np.zeros(3) if fix else db
    r = rem(np.linalg.norm(D))
    A, B = max(abs(am), abs(ap)), max(abs(bm), abs(bp))
    N = np.sqrt(1 + A * A + B * B)
    # y / q_3 = x - d x x + r'
    e1, e2, e3 = D[1] + D[2] * B + r * N, D[2] * A + D[0] + r * N, D[0] * B + D[1] * A + r * N

    def ratio(lo, hi):
        c = [v / s for v in (lo, hi) for s in (1 - e3, 1 + e3)]
        return min(c), max(c)
    aL, aU = ratio(am - e1, ap + e1)
    bL, bU = ratio(bm - e2, bp + e2)
    a0, ha, b0, hb = (aL + aU) / 2, (aU - aL) / 2, (bL + bU) / 2, (bU - bL) / 2
    Ny = np.sqrt(1 + max(abs(aL), abs(aU)) ** 2 + max(abs(bL), abs(bU)) ** 2)
    rows, rhs = [], []

    def add(y, d, w, h):
        rows.append(np.concatenate([y, -y, d, w])); rhs.append(h)
    Z = np.zeros(3)
    q3w, q3s = np.array([b0, -a0, 0]), D[0] * hb + D[1] * ha
    q1w, q1s = np.array([0, 1, -b0]), D[2] * hb
    q2w, q2s = np.array([-1, 0, a0]), D[2] * ha
    for yy, qw, qs, lo, hi in ((y1, q1w, q1s, am, ap), (y2, q2w, q2s, bm, bp)):
        for sg, t in ((1, hi), (-1, lo)):
            s = qs + abs(t) * q3s + r * Ny * np.sqrt(1 + t * t)
            add(sg * (yy - t * y3) - s * y3, Z, sg * (qw - t * q3w), 0.0)
    for yy, lo, hi in ((y1, aL, aU), (y2, bL, bU)):
        add(yy - hi * y3, Z, Z, 0.0)
        add(lo * y3 - yy, Z, Z, 0.0)
    add(y3, Z, Z, zu)
    add(-y3, Z, Z, -zl)
    for b in range(3):
        E = np.eye(3)[b]
        if fix:                                             # w unused: any bounded range
            for s in (1, -1, 1, -1):
                add(Z, Z, s * E, 1.0)
            continue
        d = D[b]
        add(-d * y3, zl * E, -E, -d * zl)                   # w >= -d z + zl delta + d zl
        add(d * y3, zu * E, -E, d * zu)                     # w >=  d z + zu delta - d zu
        add(-d * y3, -zl * E, E, -d * zl)                   # w <=  d z + zl delta - d zl
        add(d * y3, -zu * E, E, d * zu)                     # w <= -d z + zu delta + d zu
    return np.array(rows), np.array(rhs)


class Problem:
    def __init__(self, sc, cams, eps, scheme, rotb, depth, min_views=2):
        cnt = {}
        for i in cams:
            for k in sc.det[i]:
                cnt[k] = cnt.get(k, 0) + 1
        self.L = sorted(k for k, c in cnt.items() if c >= min_views)
        pi = {k: m for m, k in enumerate(self.L)}
        self.ci = {i: m for m, i in enumerate(cams[1:])}
        A, b, P, Q = [], [], [], []
        for i in cams:
            R, C = sc.pose(i)
            for k in sc.det[i]:
                if k in pi:
                    for xn, e in zip(sc.det[i][k], sc.eps_list(i, k, eps, scheme)):
                        G, h = det_rows(R, C, sc.point(k), xn, sc.f[i], e, rotb[i] if i in self.ci else None, depth)
                        if i not in self.ci:
                            G[:, 3:9] = 0
                        A.append(G); b.append(h); P.append(pi[k]); Q.append(self.ci.get(i, len(self.ci)))
        self.A, self.b, self.P, self.Q = np.array(A), np.array(b), np.array(P), np.array(Q)
        # scale gauge: x of camera 2's centre is a constant
        m = self.Q == 0
        self.b[m] -= self.A[m, :, 3] * sc.x2
        self.A[m, :, 3] = 0
        s = np.linalg.norm(self.A, axis=2)
        self.A /= s[..., None]; self.b /= s
        self.nc, self.K = len(self.ci), len(self.L)
        self.nC = 6 * self.nc
        self.keep = np.array([j for j in range(self.nC) if j != 0])
        self.db = np.array([rotb[i] for i in cams[1:]])
        self.X0 = np.array([sc.point(k) for k in self.L])
        self.c0 = np.concatenate([np.r_[sc.pose(i)[1], 0, 0, 0] for i in cams[1:]]); self.c0[0] = 0
        o = np.argsort(self.P, kind="stable")
        self.A, self.b, self.P, self.Q = self.A[o], self.b[o], self.P[o], self.Q[o]
        self.start = np.flatnonzero(np.r_[True, np.diff(self.P) > 0])
        self.AT = self.A.transpose(0, 2, 1).copy()
        self.x2 = sc.x2

    # unknowns: c (6 per camera: C, delta), X (K, 3), w (n, 3). Rows: local (n, 22) and delta bounds (nc, 3, 2)
    def mul(self, c, X, w):
        cc = np.vstack([c.reshape(-1, 6), np.zeros(6)])[self.Q]
        d = c.reshape(-1, 6)[:, 3:]
        return (self.A @ np.hstack([X[self.P], cc, w])[..., None])[..., 0], np.stack([d, -d], 2)

    def tmul(self, y, yb):
        g = (self.AT @ y[..., None])[..., 0]
        gc = np.stack([np.bincount(self.Q, g[:, 3 + j], self.nc + 1)[:-1] for j in range(6)], 1)
        gc[:, 3:] += yb[..., 0] - yb[..., 1]
        gc = gc.ravel(); gc[0] = 0
        return gc, np.add.reduceat(g[:, :3], self.start), g[:, 9:]

    def factor(self, D, Db):
        H = self.AT @ (self.A * D[..., None])
        Wi = np.linalg.inv(H[:, 9:, 9:])
        B = H[:, :9, 9:] @ Wi
        H9 = H[:, :9, :9] - B @ H[:, 9:, :9]
        Vi = np.linalg.inv(np.add.reduceat(H9[:, :3, :3], self.start))
        W = np.zeros((self.K, 3, self.nc + 1, 6))
        np.add.at(W, (self.P, slice(None), self.Q), H9[:, :3, 3:])
        W = W[:, :, :-1].reshape(self.K, 3, self.nC)
        S = np.zeros((self.nc + 1, 6, 6)); np.add.at(S, self.Q, H9[:, 3:, 3:])
        M = np.zeros((self.nC, self.nC))
        for m in range(self.nc):
            M[6 * m:6 * m + 6, 6 * m:6 * m + 6] = S[m] + np.diag(np.r_[0, 0, 0, Db[m].sum(1)])
        VW = Vi @ W
        M -= W.reshape(-1, self.nC).T @ VW.reshape(-1, self.nC)
        M = M[np.ix_(self.keep, self.keep)]
        sc = 1 / np.sqrt(np.maximum(np.diag(M), 1e-300))
        Mi = np.linalg.inv(M * sc[:, None] * sc + 1e-13 * np.eye(len(M))) * sc[:, None] * sc
        Hw = H[:, 9:, :9]

        def solve1(rc, rX, rw):
            t = (B @ rw[..., None])[..., 0]
            rX = rX - np.add.reduceat(t[:, :3], self.start)
            rc = rc - np.stack([np.bincount(self.Q, t[:, 3 + j], self.nc + 1)[:-1] for j in range(6)], 1).ravel()
            VX = (Vi @ rX[..., None])[..., 0]
            c = np.zeros(self.nC)
            c[self.keep] = Mi @ (rc - W.reshape(-1, self.nC).T @ VX.ravel())[self.keep]
            X = VX - (VW.reshape(-1, self.nC) @ c).reshape(-1, 3)
            z = np.hstack([X[self.P], np.vstack([c.reshape(-1, 6), np.zeros(6)])[self.Q]])
            return c, X, (Wi @ (rw - (Hw @ z[..., None])[..., 0])[..., None])[..., 0]

        def solve(*r):
            x = solve1(*r)
            for _ in range(2):                              # iterative refinement
                u, ub = self.mul(*x)
                g = self.tmul(D * u, Db * ub)
                dx = solve1(*[a - b for a, b in zip(r, g)])
                x = tuple(a + b for a, b in zip(x, dx))
            return x
        return solve

    def maximise(self, oc, oX=None, tol=1e-6, iters=100):
        """max oc.c + oX.X. Returns value (dual), relative gap, dual residual, iterations, c."""
        oX = np.zeros((self.K, 3)) if oX is None else oX
        ob = (oc, oX, np.zeros((len(self.P), 3)))
        x = (self.c0.copy(), self.X0.copy(), np.zeros((len(self.P), 3)))
        b, bb = self.b, np.stack([self.db, self.db], 2)
        u, ub = self.mul(*x)
        s, sb = np.maximum(b - u, 1e-5), np.maximum(bb - ub, 1e-5)
        n = s.size + sb.size
        y, yb = 1e-4 / s, 1e-4 / sb
        for it in range(iters):
            u, ub = self.mul(*x)
            rp, rpb = b - u - s, bb - ub - sb
            g = self.tmul(y, yb)
            rd = [a - q for a, q in zip(ob, g)]
            mu = (np.vdot(s, y) + np.vdot(sb, yb)) / n
            pv = oc @ x[0] + np.vdot(oX, x[1])
            res = sum(np.abs(q).sum() for q in rd)
            if n * mu < tol and res < tol and np.abs(rp).max() < 1e-8:
                break
            solve = self.factor(y / s, yb / sb)

            def step(tc, tcb):                              # s dy + y ds = tc
                h, hb = (tc - y * rp) / s, (tcb - yb * rpb) / sb
                gg = self.tmul(h, hb)
                dx = solve(*[a - q for a, q in zip(rd, gg)])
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
        dv = np.vdot(b, y) + np.vdot(bb, yb)
        # share of the bound's dual weight on the depth-range rows / rotation bounds: what limits this extreme
        return dict(value=float(dv), primal=float(pv), gap=float(dv - pv), dres=float(res), it=it,
                    depth_active=float((y[:, 8:10] * np.abs(b[:, 8:10])).sum()), c=x[0].tolist())


_W = {}


def _init(p):
    _W["p"] = p


def _task(t):
    j, sg = t
    c = np.zeros(_W["p"].nC); c[j] = sg
    t0 = time.time()
    r = _W["p"].maximise(c)
    r["sec"] = time.time() - t0
    return j, sg, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-cams", type=int, default=30)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--scheme", default="mult")
    ap.add_argument("--rot-deg", type=float, default=1.0, help="rotation bound per axis, all cameras")
    ap.add_argument("--rot-json", default=None, help='{"image name": [x, y, z] bound in deg} (e.g. from CP)')
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=None, help="image names whose ranges are computed (default all)")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T0 = time.time()
    _, imgs, _ = read_model(a.model)
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    nm = {i: sc.imgs[i].name for i in cams}
    J = json.load(open(a.rot_json)) if a.rot_json else None
    rotb = {i: np.radians(J[nm[i]] if J else [a.rot_deg] * 3) for i in cams[1:]}
    p = Problem(sc, cams, a.eps, a.scheme, rotb, a.depth, a.min_views)
    u, _ = p.mul(p.c0, p.X0, np.zeros((len(p.P), 3)))
    print("%d cameras, %d points, %d detections, %d rows; COLMAP max violation %.1e (%.0fs)"
          % (len(cams), p.K, len(p.P), p.b.size, (u - p.b).max(), time.time() - T0), flush=True)
    sel = [i for i in cams[1:] if not a.only or nm[i] in a.only]
    tasks = [(6 * p.ci[i] + d, sg) for i in sel for d in range(6) for sg in (1, -1) if 6 * p.ci[i] + d != 0]
    res = {}
    with Pool(a.procs, initializer=_init, initargs=(p,)) as pool:
        for j, sg, r in pool.imap_unordered(_task, tasks):
            res[j, sg] = r
            if len(res) % max(1, len(tasks) // 10) == 0:
                print("  %d / %d LPs (%.0fs; last %.0fs, %d it, gap %.1e, dres %.1e)"
                      % (len(res), len(tasks), time.time() - T0, r["sec"], r["it"], r["gap"], r["dres"]), flush=True)
    gt = sc.load_gt()
    gp = sc.gt_in_gauge(gt, cams, [])[0] if gt else {}
    out = dict(args=vars(a), x2=sc.x2, cameras={})
    for i in sel:
        v = np.array([[-res[j, -1]["value"], res[j, 1]["value"]] if j else [sc.x2] * 2
                      for j in range(6 * p.ci[i], 6 * p.ci[i] + 6)])
        r = dict(lo=v[:3, 0].tolist(), hi=v[:3, 1].tolist(), rot_lo_deg=np.degrees(v[3:, 0]).tolist(),
                 rot_hi_deg=np.degrees(v[3:, 1]).tolist(), rot_bound_deg=np.degrees(rotb[i]).tolist(), colmap=sc.pose(i)[1].tolist())
        if gp:
            d = Rotation.from_matrix(gp[i][0] @ sc.pose(i)[0].T).as_rotvec()
            r.update(gt=gp[i][1].tolist(), gt_rot_deg=np.degrees(d).tolist(),
                     gt_inside=bool(np.all((gp[i][1] >= v[:3, 0] - 1e-6) & (gp[i][1] <= v[:3, 1] + 1e-6))),
                     gt_rot_inside=bool(np.all((d >= v[3:, 0] - 1e-6) & (d <= v[3:, 1] + 1e-6))))
        out["cameras"][nm[i]] = r
    out["lps"] = [dict(j=j, sg=sg, **{k: v for k, v in r.items() if k != "c"}) for (j, sg), r in res.items()]
    out["worst_gap"], out["worst_dres"] = max(r["gap"] for r in res.values()), max(r["dres"] for r in res.values())
    W = np.array([np.subtract(r["hi"], r["lo"]) for r in out["cameras"].values()])
    out["median_widest_axis"] = float(np.median(W.max(1)))
    json.dump(out, open(a.out, "w"), indent=1)
    print("widest axis: median %.3f max %.3f (gauge); per-axis median %s; GT centre inside %s, rotation %s / %d; worst gap %.1e, "
          "dual residual %.1e; %.0fs -> %s" % (np.median(W.max(1)), W.max(), np.median(W, 0).round(3),
          sum(r.get("gt_inside", 0) for r in out["cameras"].values()), sum(r.get("gt_rot_inside", 0) for r in out["cameras"].values()),
          len(W), out["worst_gap"], out["worst_dres"], time.time() - T0, a.out), flush=True)


if __name__ == "__main__":
    main()
