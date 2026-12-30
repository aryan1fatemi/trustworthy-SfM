"""Fast exact solver for the range LPs of known_rotation.py (fixed R and --rot), same LP, same numbers as HiGHS.

Every row of the LP touches one camera (C_i[, delta_i]) and one point X_k, so A^T D A is block-arrow: the points are
eliminated as independent 3x3 blocks and each interior-point step needs one dense Cholesky of the camera block only
(87 or 174 unknowns). Mehrotra predictor-corrector, started at COLMAP's solution, which is strictly feasible.

For max d.x over {A x <= b} the solver returns
  outer  the dual value b.y  (y >= 0, A^T y = d up to `res`): an upper bound on the maximum
  x      a primal feasible point with d.x <= max <= b.y,  so outer - d.x brackets the true value.
Unbounded / stalled LPs return None and are left to HiGHS.
"""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve


class SchurLP:
    def __init__(self, A, b, bounds, nC, nL, x0):
        A = A.tocsr(); n = A.shape[1]; nP = nC + 3 * nL                        # columns: C | X | delta
        lo = np.array([-np.inf if v[0] is None else v[0] for v in bounds], float)
        hi = np.array([np.inf if v[1] is None else v[1] for v in bounds], float)
        self.fix = np.flatnonzero(lo == hi)                                    # scale gauge
        self.nC, self.nL, self.n, self.nP = nC, nL, n, nP
        rot = n > nP
        ncam = nC // 3
        self.q = q = 6 if rot else 3
        # dense row pieces
        m = A.shape[0]
        coo = A.tocoo()
        r, c, v = coo.row, coo.col, coo.data
        ap, ac = np.zeros((m, 3)), np.zeros((m, q))
        cam, pt = np.full(m, -1), np.full(m, -1)
        s = (c >= nC) & (c < nP); pt[r[s]] = (c[s] - nC) // 3; ap[r[s], (c[s] - nC) % 3] = v[s]
        s = c < nC; cam[r[s]] = c[s] // 3; ac[r[s], c[s] % 3] = v[s]
        if rot:
            s = c >= nP; cam[r[s]] = (c[s] - nP) // 3; ac[r[s], 3 + (c[s] - nP) % 3] = v[s]
        self.rows_main = m
        # finite variable bounds (the delta boxes) become extra rows
        free = np.setdiff1d(np.arange(n), self.fix)
        jb = [j for j in free if np.isfinite(hi[j])]; jl = [j for j in free if np.isfinite(lo[j])]
        self.jb, self.jl = np.array(jb, int), np.array(jl, int)
        E = sp.csr_matrix((np.ones(len(jb)), (range(len(jb)), jb)), (len(jb), n))
        F = sp.csr_matrix((-np.ones(len(jl)), (range(len(jl)), jl)), (len(jl), n))
        self.A = sp.vstack([A, E, F]).tocsr(); self.b = np.r_[b, hi[jb], -lo[jl]]
        self.AT = self.A.T.tocsr()
        # camera-block column of every camera unknown, gauge column removed
        col = np.full((ncam, q), -1); col[:, :3] = np.arange(nC).reshape(-1, 3)
        if rot:
            col[:, 3:] = nP + np.arange(3 * ncam).reshape(-1, 3)
        self.ccols = np.array([j for j in col.ravel() if j not in set(self.fix)])
        inv = np.full(n, -1); inv[self.ccols] = np.arange(len(self.ccols))
        self.inv, self.nc = inv, len(self.ccols)
        cidx = inv[col]                                                        # ncam x q, -1 = fixed
        # aggregators
        one = np.ones(m)
        self.Gp = sp.csr_matrix((one, (pt, np.arange(m))), (nL, m))
        hc = np.flatnonzero(cam >= 0)
        self.Gc = sp.csr_matrix((np.ones(len(hc)), (cam[hc], hc)), (ncam, m))
        key, pair = np.unique(cam[hc].astype(np.int64) * nL + pt[hc], return_inverse=True)
        self.Gx = sp.csr_matrix((np.ones(len(hc)), (pair, hc)), (len(key), m))
        self.pcam, self.ppt = key // nL, key % nL
        self.Opp = np.einsum("ri,rj->rij", ap, ap).reshape(m, 9)
        self.Occ = np.einsum("ri,rj->rij", ac, ac).reshape(m, q * q)
        self.Ocp = np.einsum("ri,rj->rij", ac, ap).reshape(m, 3 * q)
        self.cidx = cidx
        self.x0 = np.asarray(x0, float).copy()
        self.x0[self.fix] = lo[self.fix]
        self.s0 = self.b - self.A @ self.x0
        assert self.s0.min() > 0, "start is not strictly feasible (%.2e)" % self.s0.min()

    # ---- factorisation of A^T D A (+ tiny regularisation) and solves
    def factor(self, d):
        m, nL, q = self.rows_main, self.nL, self.q
        dm = d[:m, None]
        Hpp = (self.Gp @ (dm * self.Opp)).reshape(nL, 3, 3)
        Hcc = (self.Gc @ (dm * self.Occ)).reshape(-1, q, q)
        Hcp = (self.Gx @ (dm * self.Ocp)).reshape(-1, q, 3)
        Hpp += (1e-14 * np.trace(Hpp, axis1=1, axis2=2))[:, None, None] * np.eye(3)
        Li = np.linalg.inv(np.linalg.cholesky(Hpp))
        W = Hcp @ np.transpose(Li, (0, 2, 1))[self.ppt]                        # Hcp L^-T
        full = np.zeros((self.nc + 1, 3 * nL))                                 # last row: fixed unknowns (dropped)
        full[self.cidx[self.pcam][:, :, None], 3 * self.ppt[:, None, None] + np.arange(3)] = W
        Wd = full[:-1]
        S = np.zeros((self.nc + 1, self.nc + 1))
        S[self.cidx[:, :, None], self.cidx[:, None, :]] += Hcc
        S = S[:-1, :-1]
        k = len(self.jb)
        if k:
            np.add.at(S, (self.inv[self.jb], self.inv[self.jb]), d[m:m + k])
            np.add.at(S, (self.inv[self.jl], self.inv[self.jl]), d[m + k:])
        S = S - Wd @ Wd.T
        S[np.diag_indices(self.nc)] *= 1 + 1e-13
        self.Li, self.Wd, self.Sf = Li, Wd, cho_factor(S, lower=True, check_finite=False)

    def solve(self, g):
        gp = (self.Li @ g[self.nC:self.nP].reshape(-1, 3, 1)).ravel()
        yc = cho_solve(self.Sf, g[self.ccols] - self.Wd @ gp, check_finite=False)
        yp = np.transpose(self.Li, (0, 2, 1)) @ (gp - self.Wd.T @ yc).reshape(-1, 3, 1)
        x = np.zeros(self.n); x[self.ccols] = yc; x[self.nC:self.nP] = yp.ravel()
        return x

    def kkt(self, d, g):
        x = self.solve(g)
        for _ in range(2):                                                     # iterative refinement
            r = g - self.AT @ (d * (self.A @ x)); r[self.fix] = 0
            x += self.solve(r)
        return x

    def maximize(self, obj, tol=1e-8, iters=100):
        """max obj.x; returns (outer value, feasible x, dual residual) or None.
        Primal: A x + s = b, s > 0 (kept exactly); dual: A^T y = obj, y > 0."""
        A, AT, b = self.A, self.AT, self.b
        obj = np.asarray(obj, float)
        assert not np.any(obj[self.fix])
        bf = b - A[:, self.fix] @ self.x0[self.fix]                            # rhs with the gauge moved over
        x, s, m = self.x0.copy(), self.s0.copy(), len(b)
        y = 1e-3 * np.median(s) / s

        def amax(v, dv):
            neg = dv < 0
            return min(1.0, 0.995 * (-v[neg] / dv[neg]).min()) if neg.any() else 1.0

        for _ in range(iters):
            rd = AT @ y - obj; rd[self.fix] = 0
            pv, dv, res = obj @ x, bf @ y, np.abs(rd).max()
            if res < 1e-9 and abs(dv - pv) < tol * (1 + abs(pv)):
                return (dv, x, res) if (A @ x - b).max() < 1e-9 else None
            mu, d = s @ y / m, y / s
            try:
                self.factor(d)
            except np.linalg.LinAlgError:
                return None

            def step(rc):
                g = AT @ (rc / s) - rd; g[self.fix] = 0
                dx = self.kkt(d, g)
                Adx = A @ dx
                return dx, -Adx, (y * Adx - rc) / s
            dx, ds, dy = step(s * y)
            mua = (s + amax(s, ds) * ds) @ (y + amax(y, dy) * dy) / m
            dx, ds, dy = step(s * y + ds * dy - (mua / mu) ** 3 * mu)
            ap = amax(s, ds)
            x = x + ap * dx; s = s + ap * ds; y = y + amax(y, dy) * dy      # s updated, not recomputed: b - A x loses
                                                                             # all digits of slacks near 1e-14
            if not np.isfinite(s).all() or s.min() <= 0 or np.abs(x).max() > 1e7:
                return None
        return None
