"""SLUE baseline on an SfM scene: one ellipsoid per camera pose, 3D points treated as KNOWN, cameras independent.

Method: Shaikewitz, Georgiou, Carlone, "Uncertainty Quantification for Visual Object Pose Estimation: S-Lemma Ellipsoidal
Bounds", IEEE T-RO 2026. Own implementation. Their object pose (R, t), K (R b + t), is the world-to-camera pose of a static
scene whose points are b.

Coordinates. For camera i with COLMAP pose (R_hat, C_hat) a point is written y = R_hat (X - C_hat), and
    q = E y + t,    E = R R_hat^T  (E = I at COLMAP's pose),    t = R (C_hat - C),  so |t| = centre error.
This is a linear change of the paper's variables that makes t a centre error instead of COLMAP's t.

Constraints per detection, with window edges a-, a+ (x) and b-, b+ (y) as in mccormick_lp.py:
    a- q3 <= q1 <= a+ q3,   b- q3 <= q2 <= b+ q3,   q3 >= 0.
The ellipsoid z^T H z <= 1 (centred at COLMAP's pose) of least volume is found such that
    z^T H z - 1  =  sum sigma_i(z) g_i(z) + sum tau_j(z) h_j(z) - SOS,     sigma_i >= 0,   g_i <= 0 and h_j = 0 on the set.
  --order 1   E as a matrix (12 unknowns), sigma_i and tau_j constants. The linear rows have no t^2 terms, so on their own
              they cannot give H > 0; the product of each lower / upper pair (a quadratic row) is added. It is implied by
              the pair, so the bound stays valid. All detections are used.
  --order 2   E as a unit quaternion (7 unknowns), sigma_i SOS of degree 2 (paper, appendix D). Uses --max-points
              detections: those active in linearised LPs, then evenly spaced ones. Leaving rows out keeps an outer bound.

--points colmap   COLMAP's points (the SfM baseline)
--points gt       points lifted from the GT depth maps (SLUE in its own setting)

epsilon is a user input, with the same windows as our LPs (known_rotation.py, mccormick_lp.py): --eps 3 --scheme mult, i.e.
max(eps, 1.5 x COLMAP's residual) px, at most 3 eps. No calibration and no random numbers. Statement: IF the points are right
and every detection used is within its window, the true pose is in the ellipsoid. GT is used for evaluation and --points gt only.

    python slue.py --scene <scene> --model "<scene>/COLMAP results exhaustive" --order 2 --procs 16 --out slue.json
"""
import json
import time
import argparse
import itertools
import numpy as np
from collections import Counter
from multiprocessing import Pool
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

from geom import Scene, registration_order
from colmap_io import read_model


# ---------------------------------------------------------------------------- detections of one camera
def detections(sc, i, pts, eps, scheme, min_views):
    """y (n, 3) points in COLMAP's camera frame, win (n, 4) = a-, a+, b-, b+ (normalised image coordinates)."""
    R, C = sc.pose(i)
    fx, fy = sc.f[i]
    y, win = [], []
    for k in sc.det[i]:
        if k not in pts or sum(k in d for d in sc.det.values()) < min_views:
            continue
        for xn, e in zip(sc.det[i][k], sc.eps_list(i, k, eps, scheme)):
            y.append(R @ (pts[k] - C))
            win.append([xn[0] - e / fx, xn[0] + e / fx, xn[1] - e / fy, xn[1] + e / fy])
    return np.array(y).reshape(-1, 3), np.array(win).reshape(-1, 4)


def worst(y, win, E, t):
    """largest |reprojection error| / window half-width at pose (E, t) (<= 1: all windows hold); inf if a point is behind."""
    q = y @ E.T + t
    if len(q) == 0 or (q[:, 2] <= 0).any():
        return float("inf")
    p = q[:, :2] / q[:, 2:]
    mid = np.c_[win[:, 0] + win[:, 1], win[:, 2] + win[:, 3]] / 2
    half = np.c_[win[:, 1] - win[:, 0], win[:, 3] - win[:, 2]] / 2
    return float(np.max(np.abs(p - mid) / half))


def lin_rows(y, win):
    """rows A (delta, t) <= b of the windows with E ~ I + [delta]x; 4 consecutive rows per detection.
    Only used for scaling, choosing detections and the sanity check, never in the certificate."""
    n = len(y)
    J = np.zeros((n, 3, 6))                                  # q = y + delta x y + t
    J[:, 0, 1], J[:, 0, 2] = y[:, 2], -y[:, 1]
    J[:, 1, 2], J[:, 1, 0] = y[:, 0], -y[:, 2]
    J[:, 2, 0], J[:, 2, 1] = y[:, 1], -y[:, 0]
    J[:, :, 3:] = np.eye(3)
    A, b = [], []
    for axis, col, sg in ((0, 0, -1), (0, 1, 1), (1, 2, -1), (1, 3, 1)):
        w = win[:, col]
        A.append(sg * (J[:, axis] - w[:, None] * J[:, 2]))
        b.append(-sg * (y[:, axis] - w * y[:, 2]))
    return np.stack(A, 1).reshape(4 * n, 6), np.stack(b, 1).ravel()


def linearised(y, win):
    """(status, extents (6,), Counter of active detections, extreme poses). Extents: largest |coordinate| per axis."""
    A, b = lin_rows(y, win)
    s = 1 / np.maximum(np.linalg.norm(A, axis=1), 1e-12)
    A, b = A * s[:, None], b * s
    act, V = Counter(), []

    def solve(c):
        r = linprog(-c, A_ub=A, b_ub=b, bounds=[(None, None)] * 6, method="highs")
        if r.status != 0:
            return r.status
        V.append(r.x)
        for m in np.flatnonzero(r.ineqlin.marginals < -1e-9):
            act[int(m) // 4] += 1
        return 0

    for c in np.vstack([np.eye(6), -np.eye(6)]):
        st = solve(c)
        if st == 2:
            return "empty", None, act, V
        if st != 0:
            return "unbounded", None, act, V
    ext = np.max(np.abs(np.array(V)), axis=0)
    for i, j in itertools.combinations(range(6), 2):         # 60 fixed directions: +-axis i +-axis j
        for si, sj in itertools.product((1, -1), repeat=2):
            solve((si * np.eye(6)[i] + sj * np.eye(6)[j]) / np.maximum(ext, 1e-9))
    return "ok", ext, act, V


# ---------------------------------------------------------------------------- polynomials
def monos(n, d):
    """exponent tuples of all monomials in n variables of degree <= d."""
    out = []
    for deg in range(d + 1):
        for c in itertools.combinations_with_replacement(range(n), deg):
            e = [0] * n
            for j in c:
                e[j] += 1
            out.append(tuple(e))
    return out


def add(*es):
    return tuple(map(sum, zip(*es)))


class Algebra:
    """coefficient bookkeeping; quadratics are symmetric matrices over z = (1, z_1 .. z_n)."""

    def __init__(self, n, kappa):
        self.n = n
        self.z = monos(n, 1)                                 # (1, z_1, .., z_n), in this order
        self.mult = monos(n, kappa)                          # basis of the SOS multipliers
        self.tau = monos(n, 2 * kappa)                       # monomials of the equality multipliers
        self.gram = monos(n, kappa + 1)
        self.idx = {e: m for m, e in enumerate(monos(n, 2 * kappa + 2))}
        self.M = len(self.idx)

    def coefs(self, G):
        c = {}
        for a in range(self.n + 1):
            for b in range(self.n + 1):
                if G[a, b] != 0:
                    e = add(self.z[a], self.z[b])
                    c[e] = c.get(e, 0.0) + G[a, b]
        return c

    def times_gram(self, G, basis):
        """matrix B with B vec(S) = coefficients of (basis^T S basis) (z^T G z)."""
        g = self.coefs(G)
        L = len(basis)
        r, c, v = [], [], []
        for a in range(L):
            for b in range(L):
                ab = add(basis[a], basis[b])
                for e, x in g.items():
                    r.append(self.idx[add(ab, e)]); c.append(a + L * b); v.append(x)
        return coo_matrix((v, (r, c)), shape=(self.M, L * L)).tocsr()

    def times_poly(self, G):
        """matrix B with B tau = coefficients of tau(z) (z^T G z)."""
        g = self.coefs(G)
        r, c, v = [], [], []
        for a, t in enumerate(self.tau):
            for e, x in g.items():
                r.append(self.idx[add(t, e)]); c.append(a); v.append(x)
        return coo_matrix((v, (r, c)), shape=(self.M, len(self.tau))).tocsr()


def sym(u, v):
    """quadratic form of the product of the affine functions u.z and v.z."""
    return (np.outer(u, v) + np.outer(v, u)) / 2


SYM6 = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def forms_matrix(y, win, ext):
    """order 1. z = (1, a / sa, s / ss, t / st): E = I + [a]x + S(s), a = axis sin(angle), S symmetric."""
    sa, st = np.maximum(ext[:3], 1e-7), np.maximum(ext[3:], 1e-7)
    ss = max(float(sa @ sa) / 2, 1e-10)                      # S = (1 - cos)(axis axis^T - I): second order
    n, one = 12, np.eye(13)[0]
    var = np.eye(13)
    a = [sa[k] * var[1 + k] for k in range(3)]
    E = [[one * (r == c) for c in range(3)] for r in range(3)]
    for (r, c), x, sg in (((0, 1), 2, -1), ((0, 2), 1, 1), ((1, 0), 2, 1), ((1, 2), 0, -1), ((2, 0), 1, -1), ((2, 1), 0, 1)):
        E[r][c] = E[r][c] + sg * a[x]
    for m, (r, c) in enumerate(SYM6):
        E[r][c] = E[r][c] + ss * var[4 + m]
        if r != c:
            E[c][r] = E[c][r] + ss * var[4 + m]
    t = [st[k] * var[10 + k] for k in range(3)]
    ineq, eq = [], []
    for p, w in zip(y, win):
        q = [sum(p[c] * E[r][c] for c in range(3)) + t[r] for r in range(3)]
        ineq.append(sym(one, -q[2]))
        for ax, lo, hi in ((0, w[0], w[1]), (1, w[2], w[3])):
            l, u = lo * q[2] - q[ax], q[ax] - hi * q[2]      # both <= 0 on the set
            ineq += [sym(one, l), sym(one, u), -sym(l, u)]
    col = [[E[r][c] for r in range(3)] for c in range(3)]
    for i in range(3):
        for j in range(i, 3):
            eq.append(sum(sym(col[i][r], col[j][r]) for r in range(3)) - (i == j) * sym(one, one))
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):        # column_i x column_j = column_k
        for r in range(3):
            r1, r2 = (r + 1) % 3, (r + 2) % 3
            eq.append(sym(col[i][r1], col[j][r2]) - sym(col[i][r2], col[j][r1]) - sym(one, col[k][r]))
    return n, ineq, eq, np.r_[sa, [ss] * 6, st]


def forms_quaternion(y, win, ext):
    """order 2. z = (1, (w - 1) / s0, v / sv, t / st): unit quaternion (w, v), v = axis sin(angle / 2), w >= 0."""
    sv, st = np.maximum(ext[:3] / 2, 1e-7), np.maximum(ext[3:], 1e-7)
    s0 = max(float(sv @ sv) / 2, 1e-10)
    n, var = 7, np.eye(8)
    one = var[0]
    Q = [one + s0 * var[1]] + [sv[k] * var[2 + k] for k in range(3)]
    P = lambda i, j: sym(Q[i], Q[j])
    E = [[P(0, 0) + P(1, 1) - P(2, 2) - P(3, 3), 2 * (P(1, 2) - P(0, 3)), 2 * (P(1, 3) + P(0, 2))],
         [2 * (P(1, 2) + P(0, 3)), P(0, 0) - P(1, 1) + P(2, 2) - P(3, 3), 2 * (P(2, 3) - P(0, 1))],
         [2 * (P(1, 3) - P(0, 2)), 2 * (P(2, 3) + P(0, 1)), P(0, 0) - P(1, 1) - P(2, 2) + P(3, 3)]]
    ineq = [sym(one, -Q[0])]
    for p, w in zip(y, win):
        q = [sum(p[c] * E[r][c] for c in range(3)) + sym(one, st[r] * var[5 + r]) for r in range(3)]
        ineq.append(-q[2])
        for ax, lo, hi in ((0, w[0], w[1]), (1, w[2], w[3])):
            ineq += [lo * q[2] - q[ax], q[ax] - hi * q[2]]
    eq = [sum(P(k, k) for k in range(4)) - sym(one, one)]
    return n, ineq, eq, np.r_[s0, sv, st]


# ---------------------------------------------------------------------------- the SDP
def ellipsoid(n, ineq, eq, kappa, solver):
    """H (n, n) of the least-volume certified ellipsoid z^T H z <= 1, and checks of the certificate."""
    import cvxpy as cp
    al = Algebra(n, kappa)
    vec = lambda X, k: cp.reshape(X, (k, 1), order="F")
    unit = lambda G: G / np.abs(G).max()
    cons, total = [], 0
    if kappa == 0:
        lam = cp.Variable((len(ineq), 1), nonneg=True)
        B = np.hstack([al.times_gram(unit(G), al.mult).toarray() for G in ineq])
        total = total + B @ lam
    else:
        L = len(al.mult)
        for G in ineq:
            S = cp.Variable((L, L), PSD=True)
            total = total + al.times_gram(unit(G), al.mult) @ vec(S, L * L)
    for G in eq:
        total = total + al.times_poly(unit(G)) @ cp.Variable((len(al.tau), 1))
    g = len(al.gram)
    one = np.zeros((n + 1, n + 1)); one[0, 0] = 1.0
    H, SOS = cp.Variable((n, n), PSD=True), cp.Variable((g, g), PSD=True)
    zvec = al.z[1:]
    Hm = coo_matrix((np.ones(n * n), ([al.idx[add(zvec[a], zvec[b])] for b in range(n) for a in range(n)], np.arange(n * n))),
                    shape=(al.M, n * n)).tocsr()
    c0 = np.zeros((al.M, 1)); c0[al.idx[al.z[0]]] = 1.0
    gap = total - Hm @ vec(H, n * n) + c0 - al.times_gram(one, al.gram) @ vec(SOS, g * g)
    cons.append(gap == 0)
    prob = cp.Problem(cp.Maximize(cp.log_det(H)), cons)
    prob.solve(solver=solver)
    if H.value is None:
        return None, dict(status=prob.status)
    return (H.value + H.value.T) / 2, dict(status=prob.status, residual=float(np.abs(gap.value).max()),
                                           min_eig=float(np.linalg.eigvalsh((SOS.value + SOS.value.T) / 2)[0]))


def z_of(order, scl, E, t):
    """coordinates z of a pose in the parametrisation of the given order."""
    if order == 1:
        a = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
        S = (E + E.T) / 2 - np.eye(3)
        return np.r_[a, [S[r, c] for r, c in SYM6], t] / scl
    q = Rotation.from_matrix(E).as_quat()                    # x, y, z, w
    q = q if q[3] >= 0 else -q
    return np.r_[q[3] - 1, q[:3], t] / scl


# ---------------------------------------------------------------------------- one camera
_W = {}


def _init(data):
    _W.update(data)


def camera(i):
    W, t0 = _W, time.time()
    a, d = W["args"], W["cam"][i]
    y, win, out = d["y"], d["win"], dict(detections=len(d["y"]), gt_fits_windows=d.get("gt_fits"))
    if len(y) < 4:
        return i, dict(out, status="fewer than 4 detections")
    st, ext, act, V = linearised(y, win)
    if st != "ok":                                           # empty: no pose fits all windows (at first order)
        return i, dict(out, status="linearised set " + st)
    use = np.arange(len(y))
    if a["order"] == 2 and len(y) > a["max_points"]:
        use = [m for m, _ in act.most_common(a["max_points"])]
        rest = np.setdiff1d(np.arange(len(y)), use)
        m = a["max_points"] - len(use)
        use = np.array(use + list(rest[np.linspace(0, len(rest) - 1, m).astype(int)] if m > 0 else []), int)
    n, ineq, eq, scl = (forms_matrix if a["order"] == 1 else forms_quaternion)(y[use], win[use], ext)
    try:
        H, chk = ellipsoid(n, ineq, eq, a["order"] - 1, a["solver"])
    except Exception as ex:                                  # solver failure: report it, keep the other cameras
        return i, dict(out, status="solver error: %s" % ex, seconds=time.time() - t0)
    out.update(chk, used=len(use), seconds=time.time() - t0)
    if H is None or chk["status"] not in ("optimal", "optimal_inaccurate"):
        return i, out
    # shape matrix (inverse of H) in (half-)angle and centre coordinates, original units
    S = np.linalg.inv(H) * np.outer(scl, scl)
    r = [0, 1, 2] if a["order"] == 1 else [1, 2, 3]
    k = r + list(range(n - 3, n))
    S6 = S[np.ix_(k, k)]                                     # (a or v, t)
    top = float(np.sqrt(np.linalg.eigvalsh(S6[:3, :3])[-1]))      # largest sin(angle) or sin(angle / 2)
    f = 1 if a["order"] == 1 else 2
    ang = f * np.arcsin(top) if top < 1 else np.pi           # order 1: assumes |angle| <= 90 deg, as in the paper
    grow = ang / top if top < 1 else np.inf                  # rotation vector component <= grow x component of a (or v)
    R = d["R"]
    tmax = float(np.sqrt(np.linalg.eigvalsh(S6[3:, 3:])[-1]))
    # C - C_hat = -R_hat^T E^T t: box of R_hat^T t, plus the effect of E
    half = np.sqrt(np.diag(R.T @ S6[3:, 3:] @ R)) + 2 * np.sin(min(ang, np.pi) / 2) * tmax
    J = np.diag([f] * 3 + [1] * 3)                           # small-angle rotation vector (rad), t
    out.update(centre_half=half.tolist(), centre_width=float(2 * half.max()), angle_max_deg=float(np.degrees(ang)),
               rot_half_deg=np.degrees(np.sqrt(np.diag(S6)[:3]) * grow).tolist() if np.isfinite(grow) else [180.0] * 3,
               shape6=(J @ S6 @ J).tolist(), volume6=float(np.pi ** 3 / 6 * np.sqrt(max(np.linalg.det(J @ S6 @ J), 0))))
    # sanity check: exactly feasible poses must be inside the ellipsoid
    best, cnt = 0.0, 0
    for x in V:
        for shrink in (1.0, 0.95, 0.8):
            E, t = Rotation.from_rotvec(shrink * x[:3]).as_matrix(), shrink * x[3:]
            if worst(y, win, E, t) <= 1:
                z = z_of(a["order"], scl, E, t)
                best, cnt = max(best, float(z @ H @ z)), cnt + 1
                break
    out.update(feasible_poses=cnt, feasible_max=best)        # feasible_max must be <= 1
    if "gt" in d:
        z = z_of(a["order"], scl, *d["gt"])
        t = d["gt"][1]
        out.update(gt_value=float(z @ H @ z), gt_inside=bool(z @ H @ z <= 1),
                   gt_centre_inside=bool(t @ np.linalg.solve(S6[3:, 3:], t) <= 1))
    return i, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-cams", type=int, default=30)
    ap.add_argument("--order", type=int, default=2, choices=[1, 2])
    ap.add_argument("--points", default="colmap", choices=["colmap", "gt"])
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--scheme", default="mult", choices=["fixed", "mult", "add", "lev"])
    ap.add_argument("--min-views", type=int, default=3)
    ap.add_argument("--max-points", type=int, default=40, help="detections per camera at order 2")
    ap.add_argument("--solver", default="CLARABEL", help="cvxpy solver with PSD and exponential cones: CLARABEL, MOSEK, SCS")
    ap.add_argument("--only", nargs="*", default=None, help="image names (default: all but the gauge camera)")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    _, imgs, _ = read_model(a.model)
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    nm = {i: sc.imgs[i].name for i in cams}
    gt = sc.load_gt()
    gp, gx = sc.gt_in_gauge(gt, cams, list(sc.pts) if a.points == "gt" else []) if gt else ({}, {})
    if a.points == "gt" and not gx:
        raise SystemExit("--points gt: no GT points (depth maps missing)")
    pts = gx if a.points == "gt" else {k: sc.point(k) for k in sc.pts}
    sel = [i for i in cams[1:] if not a.only or nm[i] in a.only]
    cam = {}
    for i in sel:
        R, C = sc.pose(i)
        y, win = detections(sc, i, pts, a.eps, a.scheme, a.min_views)
        cam[i] = dict(y=y, win=win, R=R)
        if gp:
            E, t = gp[i][0] @ R.T, gp[i][0] @ (C - gp[i][1])
            cam[i].update(gt=(E, t), gt_fits=worst(y, win, E, t) <= 1)
    print("%d cameras, %s points, order %d, eps %g px (%s); detections per camera: median %d"
          % (len(sel), a.points, a.order, a.eps, a.scheme, np.median([len(c["y"]) for c in cam.values()])), flush=True)
    if gp:
        print("true pose fits all its windows (the method's assumption): %d / %d cameras"
              % (sum(c["gt_fits"] for c in cam.values()), len(sel)), flush=True)
    out = dict(args=vars(a), cameras={})
    with Pool(a.procs, initializer=_init, initargs=(dict(args=vars(a), cam=cam),)) as p:
        for i, r in p.imap_unordered(camera, sel):
            out["cameras"][nm[i]] = r
            print("  %-8s %s | centre width %s | max angle %s deg | GT inside %s | feasible poses max %s | %s s"
                  % (nm[i], r["status"], *["%.3f" % r[k] if k in r else "-" for k in ("centre_width", "angle_max_deg")],
                     r.get("gt_inside", "-"), "%.2f" % r["feasible_max"] if "feasible_max" in r else "-",
                     "%.0f" % r["seconds"] if "seconds" in r else "-"), flush=True)
    ok = [r for r in out["cameras"].values() if "centre_width" in r]
    if ok:
        bad = [n for n, r in out["cameras"].items() if r.get("feasible_max", 0) > 1 + 1e-3 or r["status"] == "optimal_inaccurate"]
        print("solved %d / %d; centre width (widest axis) median %.3f max %.3f gauge; max angle median %.2f deg; 6D volume median "
              "%.2e; GT pose inside %d / %d%s" % (len(ok), len(sel), np.median([r["centre_width"] for r in ok]),
              max(r["centre_width"] for r in ok), np.median([r["angle_max_deg"] for r in ok]), np.median([r["volume6"] for r in ok]),
              sum(r.get("gt_inside", False) for r in ok), len(ok), "; DO NOT TRUST: %s" % bad if bad else ""))
    json.dump(out, open(a.out, "w"), indent=1)
    print("-> %s (%.0fs)" % (a.out, time.time() - t0))


if __name__ == "__main__":
    main()
