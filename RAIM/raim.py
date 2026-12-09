"""RAIM protection levels for a COLMAP reconstruction (baseline, separate from the set-based methods).

Method: Bruvik, Valentin, Schlichting, Walker, Kochenderfer, "Protection Levels for Vision-Based Pose Estimation",
DASC 2026, arXiv 2608.10023, Algorithm 1. Own implementation. The joint mode is our extension, not in the paper.

Residual-based RAIM: a protection level PL_j is a probabilistic bound on the error of state component j, including the case
that one measurement is faulty and the residual test does not notice. After linearising at the estimate and whitening,
    z = H beta + v + A_S delta_S,   v ~ N(0, I),   r = (I - H H^+) z,
    test    ||r||^2 <= tau^2,  tau^2 = chi2 quantile (1 - C_REQ) with N - m degrees of freedom,
    lam     noncentrality at which a fault passes the test with probability P_MD:  P[ncx2(N - m, lam^2) <= tau^2] = P_MD,
    g_Sj    worst ratio (shift of beta_j) / (norm of the residual shift) over delta_S
            = sqrt(a^T (I - h_S)^-1 a),   a = A_S^T (H^+)^T e_j,   h_S = A_S^T H H^+ A_S (2 x 2 leverage block),
    PL_j  = max_S g_Sj lam + k0 sigma_j.
Risk: I_REQ minus the probability of 2 or more faults (not monitored), half to the no-fault case (two-sided: k0), half to
the single faults, which gives P_MD. If nothing is left the result is "unavailable". One fault = one detection (2 rows).

Two versions:
  --mode pnp     the paper's: each camera alone, its 3D points taken as exact (COLMAP's). State: centre, rotation (6).
  --mode joint   all cameras and all points are the state (bundle adjustment), so the error of the points is included.
                 Also gives protection levels for 3D points (--points random ones, seed 0, the same as known_rotation.py).
Noise: isotropic, one sigma for the whole scene, from COLMAP's residuals (--sigma 0) or given in px.
P_KP, I_REQ, C_REQ are user inputs. GT is used for evaluation only.

    python raim.py --scene <scene> --model "<scene>/COLMAP results exhaustive" --mode joint --out out.json
"""
import json
import time
import argparse
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from scipy.stats import binom, chi2, ncx2, norm

from geom import Scene, registration_order
from colmap_io import read_model

EPS_VISIBLE = 1e-9              # 1 - leverage below this: the fault direction leaves no residual


def levels(n_kp, red, p_kp, i_req, c_req):
    """(k0, lam, info); k0 None = unavailable."""
    p_nm = float(binom.sf(1, n_kp, p_kp))                                   # 2 or more faults
    p_1 = float(binom.pmf(1, n_kp, p_kp))
    info = dict(n_kp=int(n_kp), redundancy=int(red), p_unmonitored=p_nm, p_single=p_1)
    left = i_req - p_nm
    if left <= 0:
        return None, None, info
    p_0 = float(binom.pmf(0, n_kp, p_kp))
    k0 = float(norm.isf(left / 2 / (2 * p_0)))                              # I_H0 = left / 2, two-sided (paper, line 4)
    p_md = min(left / 2 / p_1, 1.0) if p_1 > 0 else 1.0
    tau2 = chi2.isf(min(c_req / p_0, 1.0), red)                             # paper, line 1
    f = lambda l: ncx2.cdf(tau2, red, l * l) - p_md
    lam = 0.0 if f(1e-9) <= 0 else float(brentq(f, 1e-9, 100 + 20 * red ** 0.25))
    return k0, lam, dict(info, p_md=p_md, tau=float(np.sqrt(tau2)), lam=lam, k0=k0)


def slopes(a, h, sd):
    """worst-case slope per detection and state component; a (n, 2, j), h (n, 2, 2), sd (j,). A fault direction without any
    residual gives inf if it moves the component, 0 if it does not."""
    w, U = np.linalg.eigh(np.eye(2) - h)
    b = np.einsum("kab,kaj->kbj", U, a)
    vis = w > EPS_VISIBLE
    g2 = np.where(vis[:, :, None], b ** 2 / np.where(vis, w, 1)[:, :, None],
                  np.where(np.abs(b) > 1e-5 * sd, np.inf, 0.0))
    return np.sqrt(g2.sum(1))


def linearise(sc, cams):
    """per detection: camera, point, residual (px) and Jacobians of the projection w.r.t. C_i, rotation (left, rad), X_k."""
    cam, pt, r, Jc, Jx = [], [], [], [], []
    for i in cams:
        R, C = sc.pose(i)
        F = np.array(sc.f[i])
        for k in sc.det[i]:
            q = R @ (sc.point(k) - C)
            P = F[:, None] * np.array([[1 / q[2], 0, -q[0] / q[2] ** 2], [0, 1 / q[2], -q[1] / q[2] ** 2]])
            K = np.array([[0, -q[2], q[1]], [q[2], 0, -q[0]], [-q[1], q[0], 0]])
            for x in sc.det[i][k]:
                cam.append(i); pt.append(k); r.append(F * (np.array(x) - q[:2] / q[2]))
                Jc.append(np.hstack([-P @ R, -P @ K])); Jx.append(P @ R)
    return np.array(cam), np.array(pt), np.array(r), np.array(Jc), np.array(Jx)


def joint(cam, pt, Jc, Jx, cams, L, pts):
    """covariance and fault slopes of the joint problem, points eliminated. Jacobians already divided by sigma."""
    ci, pi = {i: m for m, i in enumerate(cams[1:])}, {k: m for m, k in enumerate(L)}
    nc, K = 6 * len(ci), len(L)
    c = np.array([ci.get(i, -1) for i in cam]); p = np.array([pi[k] for k in pt])
    V = np.zeros((K, 3, 3)); np.add.at(V, p, np.einsum("nai,naj->nij", Jx, Jx))
    W = np.zeros((K, 3, nc)); U = np.zeros((nc, nc))
    on = np.flatnonzero(c >= 0)
    idx = 6 * c[on][:, None] + np.arange(6)
    np.add.at(W, (p[on][:, None, None], np.arange(3)[None, :, None], idx[:, None, :]), np.einsum("nai,naj->nij", Jx[on], Jc[on]))
    np.add.at(U, (idx[:, :, None], idx[:, None, :]), np.einsum("nai,naj->nij", Jc[on], Jc[on]))
    Vi = np.linalg.inv(V)
    T = Vi @ W                                                              # (K, 3, nc)
    S = U - np.tensordot(W, T, ([0, 1], [0, 1]))
    keep = np.arange(1, nc)                                                 # unknown 0 = x of the 2nd centre: scale gauge
    Cc = np.zeros((nc, nc)); Cc[np.ix_(keep, keep)] = np.linalg.inv(S[np.ix_(keep, keep)])
    Cxc = -T @ Cc                                                           # cov(X_k, cameras)
    J6 = np.where((c >= 0)[:, None, None], Jc, 0.0)
    ii = 6 * np.maximum(c, 0)[:, None] + np.arange(6)
    sel = Cc[ii[:, :, None], ii[:, None, :]]                                # cov(camera i of the detection)
    xc = Cxc[p[:, None, None], np.arange(3)[None, :, None], ii[:, None, :]]
    xx = Vi[p] - np.einsum("nai,nbi->nab", Cxc[p], T[p])                    # V^-1 + T Cc T^T
    h = J6 @ sel @ J6.transpose(0, 2, 1) + Jx @ xx @ Jx.transpose(0, 2, 1)
    m = Jx @ xc @ J6.transpose(0, 2, 1); h = h + m + m.transpose(0, 2, 1)
    # cameras
    a = J6 @ Cc[ii] + Jx @ Cxc[p]
    sd = np.sqrt(np.diag(Cc))
    g = slopes(a, h, np.where(sd > 0, sd, 1)); worst = g.argmax(0)
    out = dict(sd=sd, g=g.max(0), worst=worst, h=h)
    # points
    q = np.array([pi[k] for k in pts], int)
    sp, gp = np.zeros((len(q), 3)), np.zeros((len(q), 3))
    for n, s in enumerate(q):
        Ckp = -np.einsum("kai,bi->kab", T, Cxc[s])                          # cov(X_k, X_s), k != s
        Ckp[s] += Vi[s]
        sp[n] = np.sqrt(np.diag(Ckp[s]))
        a = J6 @ Cxc[s].T[ii] + Jx @ Ckp[p]
        gp[n] = slopes(a, h, sp[n]).max(0)
    return dict(out, sd_pt=sp, g_pt=gp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-cams", type=int, default=30)
    ap.add_argument("--mode", choices=["pnp", "joint"], default="joint")
    ap.add_argument("--i-req", type=float, default=1e-3, help="integrity risk per axis")
    ap.add_argument("--c-req", type=float, default=1e-3, help="false-alarm (continuity) risk of the residual test")
    ap.add_argument("--p-kp", type=float, default=1e-6, help="prior probability that one detection is faulty")
    ap.add_argument("--sigma", type=float, default=0.0, help="keypoint noise in px; 0: from the residuals")
    ap.add_argument("--points", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    imgs = read_model(a.model)[1]
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    cam, pt, r, Jc, Jx = linearise(sc, cams)
    L = sorted(set(pt.tolist()))
    N, m = 2 * len(r), 6 * (len(cams) - 1) - 1 + 3 * len(L)
    s_hat = float(np.sqrt((r ** 2).sum() / (N - m)))                        # unit-weight estimate, joint redundancy
    s = a.sigma or s_hat
    pts = sorted(np.random.default_rng(0).choice(L, min(a.points, len(L)), replace=False).tolist())
    gt = sc.load_gt()
    gp, Xd = sc.gt_in_gauge(gt, cams, pts) if gt else ({}, {})
    g1, g2 = (gt[sc.imgs[i].name] for i in cams[:2])
    unit = float(abs((g1["R"] @ (g2["c"] - g1["c"]))[0]))                   # scene units per gauge unit
    out = dict(args=vars(a), sigma_px=s, sigma_from_residuals_px=s_hat, scene_unit=unit, cameras={}, points={},
               tails=dict(beyond_4_sigma=int((np.abs(r) > 4 * s).sum()), expected=float(2 * N * norm.sf(4)), rows=N))
    Jc, Jx = Jc / s, Jx / s
    err = {i: (gp[i][1] - sc.pose(i)[1], Rotation.from_matrix(gp[i][0] @ sc.pose(i)[0].T).as_rotvec()) for i in cams[1:]}
    if a.mode == "joint":
        J = joint(cam, pt, Jc, Jx, cams, L, pts)
        k0, lam, info = levels(len(r), N - m, a.p_kp, a.i_req, a.c_req)
        stat = float((r ** 2).sum() / s ** 2)
        out["risk"] = dict(info, available=k0 is not None, test_statistic=stat, test_passed=bool(stat <= chi2.isf(a.c_req, N - m)))
        per = {i: (J["sd"][6 * n:6 * n + 6], J["g"][6 * n:6 * n + 6], k0, lam, None) for n, i in enumerate(cams[1:])}
        out["invisible_fault_detections"] = int((np.linalg.eigvalsh(np.eye(2) - J["h"])[:, 0] <= EPS_VISIBLE).sum())
        nv = {k: int((pt == k).sum()) for k in pts}
        for n, k in enumerate(pts):
            pl = None if k0 is None else J["g_pt"][n] * lam + k0 * J["sd_pt"][n]
            out["points"][int(k)] = dict(sd=J["sd_pt"][n].tolist(), pl=None if pl is None else pl.tolist(), detections=nv[k],
                                         colmap=sc.point(k).tolist(), gt_depth=Xd[k].tolist() if k in Xd else None)
    else:
        per = {}
        for i in cams[1:]:
            u = cam == i
            H = Jc[u].reshape(-1, 6)
            Ni = np.linalg.inv(H.T @ H)
            A = Jc[u] @ Ni
            h = A @ Jc[u].transpose(0, 2, 1)
            k0, lam, info = levels(u.sum(), 2 * u.sum() - 6, a.p_kp, a.i_req, a.c_req)
            sd = np.sqrt(np.diag(Ni))
            info["step_to_optimum_sd"] = float(np.abs(A.reshape(-1, 6).T @ (r[u] / s).ravel() / sd).max())     # estimate is the LSQ optimum: ~0
            info["test_passed"] = bool((r[u] ** 2).sum() / s ** 2 <= chi2.isf(a.c_req, 2 * u.sum() - 6))
            per[i] = (sd, slopes(A, h, sd).max(0), k0, lam, info)
    for i, (sd, g, k0, lam, info) in per.items():
        e = np.abs(np.concatenate(err[i]))
        pl = None if k0 is None else g * lam + k0 * sd
        d = dict(sd=sd.tolist(), pl=None if pl is None else pl.tolist(), err=e.tolist(), colmap=sc.pose(i)[1].tolist(), **({"risk": info} if info else {}))
        if pl is not None:
            d.update(nominal=(k0 * sd).tolist(), gt_centre_inside=bool((e[:3] <= pl[:3] + 1e-12).all()), gt_rot_inside=bool((e[3:] <= pl[3:] + 1e-12).all()),
                     gt_centre_inside_nominal=bool((e[:3] <= k0 * sd[:3] + 1e-12).all()))
        out["cameras"][sc.imgs[i].name] = d
    json.dump(out, open(a.out, "w"), indent=1)
    C = [d for d in out["cameras"].values() if d["pl"]]
    if not C:
        pn = [out["risk"]["p_unmonitored"]] if a.mode == "joint" else [d["risk"]["p_unmonitored"] for d in out["cameras"].values()]
        print("%s %s: UNAVAILABLE for all cameras (P[2 or more faults] = %.2g or more > I_REQ = %g)  -> %s"
              % (a.scene.rstrip("/").split("/")[-1], a.mode, min(pn), a.i_req, a.out)); return
    W = unit * 2 * np.array([d["pl"][:3] for d in C])
    print("%s %s: sigma %.3f px; widest side of the centre box median %.4f (scene units); GT centre inside %d / %d, rotation %d / %d; "
          "fault-free part only: centre %d / %d  (%.0fs) -> %s" % (a.scene.rstrip("/").split("/")[-1], a.mode, s, np.median(W.max(1)), sum(d["gt_centre_inside"] for d in C), len(C),
          sum(d["gt_rot_inside"] for d in C), len(C), sum(d["gt_centre_inside_nominal"] for d in C), len(C), time.time() - t0, a.out))


if __name__ == "__main__":
    main()
