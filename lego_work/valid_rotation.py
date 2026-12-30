"""Rotation first: which rotations of a camera are valid, and where does the camera go for each of them?

A rotation is VALID if some complete scene (all other rotations, all centres, all points) puts every detection inside its
window. For one camera j and one axis b, the rotation error d_j[b] is fixed at an angle t and everything else is solved
for; t is then pushed outwards until no scene is found. R_i = Exp(d_i) R_hat_i, d in camera axes (as mccormick_lp.py).

Every reported angle comes with a scene that is checked exactly (true projection, no linearisation), so the range found
here is an INNER bound: these rotations cannot be removed by any correct method that uses only the windows. Failing to
find a scene proves nothing (the search is local); the OUTER side is drip_lp.py / mccormick_lp.py.
Also reported per angle: the camera centre, and the smallest RMS residual any scene with that rotation can reach
(plain least squares), i.e. how much worse than COLMAP the images fit that rotation.

--total-limit B adds a second condition: sum of |residual| (px, both axes, all detections) <= B x COLMAP's sum. Then the scene
tried at each angle is the least-squares one, and it is accepted only if both conditions hold exactly.

Search: Levenberg-Marquardt on the part of each residual beyond --aim x its window, points eliminated (Schur).
Same windows, gauge and points (>= --min-views) as drip_lp.py. GT is used for evaluation only.

    python valid_rotation.py --scene lego_spiral30 --model "lego_spiral30/COLMAP results fixedK" --out <file.json>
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
from geom import Scene, registration_order, box_normals  # noqa: E402
from colmap_io import read_model  # noqa: E402


def skew(v):
    z = np.zeros(len(v))
    return np.stack([z, -v[:, 2], v[:, 1], v[:, 2], z, -v[:, 0], -v[:, 1], v[:, 0], z], 1).reshape(-1, 3, 3)


def left_jac(d):
    """d Exp(d + e) = Exp(J e) Exp(d)."""
    th = np.linalg.norm(d, axis=1)
    K = skew(d)
    s = np.where(th < 1e-6, 1e-6, th)[:, None, None]
    return np.eye(3) + (1 - np.cos(s)) / s ** 2 * K + (s - np.sin(s)) / s ** 3 * (K @ K)


class Problem:
    """state: d (n, 3) rotation errors, C (n, 3) centres, X (K, 3) points; camera 0 fixed, x of camera 1's centre fixed."""

    def __init__(self, sc, cams, eps, scheme, min_views):
        self.names = [sc.imgs[i].name for i in cams]
        cnt = {}
        for i in cams:
            for k in sc.det[i]:
                cnt[k] = cnt.get(k, 0) + 1
        L = sorted(k for k, c in cnt.items() if c >= min_views)
        pos = {k: m for m, k in enumerate(L)}
        rows = [(pos[k], n, xn[0], xn[1], sc.f[i][0], sc.f[i][1], e) for n, i in enumerate(cams) for k in sc.det[i] if k in pos
                for xn, e in zip(sc.det[i][k], sc.eps_list(i, k, eps, scheme))]
        rows.sort(key=lambda r: r[0])
        r = np.array(rows)
        self.pt, self.cam = r[:, 0].astype(int), r[:, 1].astype(int)
        self.xy, self.f, self.eps = r[:, 2:4], r[:, 4:6], r[:, 6]
        self.start = np.flatnonzero(np.r_[True, np.diff(self.pt) > 0])
        self.Rhat = np.array([sc.pose(i)[0] for i in cams])
        self.C0 = np.array([sc.pose(i)[1] for i in cams])
        self.X0 = np.array([sc.point(k) for k in L])
        self.n, self.K = len(cams), len(L)
        self.N = np.array([box_normals(x, f, e) for x, f, e in zip(self.xy, self.f, self.eps)])     # for the exact check

    def project(self, d, C, X):
        R = Rotation.from_rotvec(d).as_matrix() @ self.Rhat
        return R, np.einsum("nab,nb->na", R[self.cam], X[self.pt] - C[self.cam])

    def res(self, q):
        """residuals (px)."""
        return self.f * (q[:, :2] / q[:, 2:] - self.xy)

    def exact_ok(self, d, C, X):
        """every detection inside its window and in front of its camera, by the window faces of geom.py."""
        q = self.project(d, C, X)[1]
        return bool(np.einsum("nrb,nb->nr", self.N, q).max() <= 0 and q[:, 2].min() > 1e-3)

    def total(self, d, C, X):
        """sum of |residual| over both axes of all detections (px)."""
        return float(np.abs(self.res(self.project(d, C, X)[1])).sum())

    def solve(self, d, C, X, pin, aim, iters):
        """minimise the residual beyond aim x window (aim None: plain least squares, px). pin: fixed column of d, or None."""
        free = np.ones(6 * self.n, bool)
        free[:6] = False                                             # gauge camera
        free[6 + 3] = False                                          # x of camera 2's centre
        if pin is not None:
            free[6 * pin[0] + pin[1]] = False
        free = np.flatnonzero(free)
        scale = np.ones(len(self.eps)) if aim is None else self.eps

        def cost(q):
            if q[:, 2].min() <= 1e-3:
                return np.inf, None
            u = self.res(q) / scale[:, None]
            h = u if aim is None else np.sign(u) * np.maximum(np.abs(u) - aim, 0)
            return 0.5 * float((h ** 2).sum()), h

        R, q = self.project(d, C, X)
        f, h = cost(q)
        lam = 1e-4
        for _ in range(iters):
            if not np.isfinite(f) or (aim is not None and np.abs(self.res(q) / scale[:, None]).max() <= 1 - 1e-6):
                break
            iz = 1 / q[:, 2]
            Jp = np.zeros((len(q), 2, 3))
            Jp[:, 0, 0], Jp[:, 1, 1] = self.f[:, 0] * iz, self.f[:, 1] * iz
            Jp[:, :, 2] = -self.f * q[:, :2] * (iz ** 2)[:, None]
            Jp /= scale[:, None, None]
            JX = Jp @ R[self.cam]
            Jc = np.concatenate([-Jp @ skew(q) @ left_jac(d)[self.cam], -JX], 2)
            w = np.ones_like(h) if aim is None else np.where(h != 0, 1.0, 1e-3)     # inactive rows only damp the step
            gX = np.add.reduceat(np.einsum("nra,nr->na", JX, h), self.start)
            gc = np.zeros((self.n, 6)); np.add.at(gc, self.cam, np.einsum("nra,nr->na", Jc, h))
            V = np.add.reduceat(np.einsum("nra,nr,nrb->nab", JX, w, JX), self.start)
            U = np.zeros((self.n, 6, 6)); np.add.at(U, self.cam, np.einsum("nra,nr,nrb->nab", Jc, w, Jc))
            W = np.zeros((self.K, 3, self.n, 6))
            np.add.at(W, (self.pt, slice(None), self.cam), np.einsum("nra,nr,nrb->nab", JX, w, Jc))
            W = W.reshape(3 * self.K, -1)[:, free]
            gcf = gc.ravel()[free]
            better = False
            for _ in range(8):
                Vi = np.linalg.inv(V + (lam * np.einsum("naa->na", V) + 1e-12)[:, :, None] * np.eye(3))
                VW = (Vi @ W.reshape(self.K, 3, -1)).reshape(3 * self.K, -1)
                S = np.zeros((6 * self.n, 6 * self.n))
                for m in range(self.n):
                    S[6 * m:6 * m + 6, 6 * m:6 * m + 6] = U[m] + lam * np.diag(np.diag(U[m]))
                S = S[np.ix_(free, free)] - W.T @ VW
                Vg = np.einsum("nab,nb->na", Vi, gX)
                dc = np.zeros(6 * self.n)
                dc[free] = -np.linalg.solve(S + 1e-10 * np.trace(S) / len(S) * np.eye(len(S)), gcf - W.T @ Vg.ravel())
                dX = -Vg - (VW @ dc[free]).reshape(-1, 3)
                dc = dc.reshape(-1, 6)
                new = d + dc[:, :3], C + dc[:, 3:], X + dX
                Rn, qn = self.project(*new)
                fn, hn = cost(qn)
                if fn < f:
                    better = True
                    break
                lam *= 8
            if not better:
                break
            gain = (f - fn) / f
            (d, C, X), R, q, f, h, lam = new, Rn, qn, fn, hn, max(lam / 5, 1e-9)
            if gain < (1e-6 if aim is None else 1e-3):
                break
        return d, C, X


_W = {}


def _init(p, a):
    _W.update(p=p, a=a)


def _search(task):
    n, b, sg = task
    p, a = _W["p"], _W["a"]
    t0 = time.time()
    prev = cur = (np.zeros((p.n, 3)), p.C0.copy(), p.X0.copy())
    tprev = t = 0.0
    step, track = a.step, []
    while time.time() - t0 < a.seconds and step >= a.min_step and t < a.max_deg:
        tn = min(t + step, a.max_deg)
        g = (tn - t) / (t - tprev) if t > tprev else 0.0             # extrapolate along the last two scenes
        s = tuple(c + g * (c - o) for c, o in zip(cur, prev))
        s[0][n, b] = sg * np.radians(tn)
        s = p.solve(*s, (n, b), None if a.total_limit else a.aim, a.iters)
        if p.exact_ok(*s) and (not a.total_limit or p.total(*s) <= a.total_limit * a.total_colmap):
            prev, tprev, cur, t = cur, t, s, tn
            z = p.project(*s)[1][:, 2] / p.project(np.zeros((p.n, 3)), p.C0, p.X0)[1][:, 2]
            track.append(dict(deg=sg * t, centre=s[1][n].tolist(), rms=float(np.sqrt((p.res(p.project(*s)[1]) ** 2).mean())),
                              max_rot_any_cam=float(np.degrees(np.abs(s[0]).max())), depth_ratio=[float(z.min()), float(z.max())]))
            step *= 1.5
        else:
            step /= 2
    ls = p.solve(*cur, (n, b), None, 30)                             # best fit the images allow at the last valid angle
    return dict(cam=p.names[n], axis=b, sign=sg, deg=t, track=track, capped=bool(t >= a.max_deg),
                timeout=bool(time.time() - t0 >= a.seconds),
                rms_best=float(np.sqrt((p.res(p.project(*ls)[1]) ** 2).mean())), sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-cams", type=int, default=30)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--scheme", default="mult")
    ap.add_argument("--min-views", type=int, default=3)
    ap.add_argument("--cams", nargs="*", default=None, help="image names (default all)")
    ap.add_argument("--total-limit", type=float, default=None, help="largest total |residual|, as a multiple of COLMAP's")
    ap.add_argument("--aim", type=float, default=0.9, help="push residuals below this fraction of the window")
    ap.add_argument("--step", type=float, default=0.5, help="first step (deg)")
    ap.add_argument("--min-step", type=float, default=0.05)
    ap.add_argument("--max-deg", type=float, default=20.0)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=30, help="time limit per search")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T0 = time.time()
    imgs = read_model(a.model)[1]
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    p = Problem(sc, cams, a.eps, a.scheme, a.min_views)
    z = (np.zeros((p.n, 3)), p.C0, p.X0)
    rms0 = float(np.sqrt((p.res(p.project(*z)[1]) ** 2).mean()))
    a.total_colmap = p.total(*z)
    print("%d cameras, %d points, %d detections; COLMAP valid: %s, RMS %.3f px (setup %.0fs)"
          % (p.n, p.K, len(p.pt), p.exact_ok(*z), rms0, time.time() - T0), flush=True)
    sel = [n for n in range(1, p.n) if not a.cams or p.names[n] in a.cams]
    tasks = [(n, b, s) for n in sel for b in range(3) for s in (1, -1)]
    res = []
    with Pool(a.procs, initializer=_init, initargs=(p, a)) as pool:
        for r in pool.imap_unordered(_search, tasks):
            res.append(r)
            print("  %3d/%d %7s %s%s valid to %6.2f deg%s, best RMS there %.3f px (%.0fs)"
                  % (len(res), len(tasks), r["cam"], "+" if r["sign"] > 0 else "-", "xyz"[r["axis"]], r["deg"],
                     " (cap)" if r["capped"] else " (time)" if r["timeout"] else "", r["rms_best"], r["sec"]), flush=True)
    gt = sc.load_gt()
    err = {}
    if gt:
        gp = sc.gt_in_gauge(gt, cams, [])[0]
        err = {sc.imgs[i].name: np.degrees(Rotation.from_matrix(gp[i][0] @ sc.pose(i)[0].T).as_rotvec()).tolist() for i in cams[1:]}
    json.dump(dict(args=vars(a), rms_colmap=rms0, order=p.names, gt_rot_deg=err, searches=res), open(a.out, "w"), indent=1)
    v = np.array([r["deg"] for r in res])
    print("valid angle per axis and sign: median %.2f, min %.2f, max %.2f deg -> %s (%.0fs)"
          % (np.median(v), v.min(), v.max(), a.out, time.time() - T0))


if __name__ == "__main__":
    main()
