"""Inner bound on the window set with unknown rotations: how large is F(eps) really?

    python inner_bound.py --scene /path/chair_spiral30 --model "/path/chair_spiral30/COLMAP results exhaustive" \
        --rot <run>_rotation_bounds.json --outer <run>_known_rotation_30cams_rot.json --procs 32 --out results_inner

F(eps) = all (rotations, centres, points) with every detection inside its window, every point in front of its cameras
and every rotation R_i = R_hat_i Exp(delta_i) with delta_i inside its box from rotation_bounds.py (the same assumption
as the outer set of known_rotation.py --rot). The outer LP gives an OUTER bound on each centre range (the true range
is inside it). This script finds feasible points of F(eps), so the range it reaches is an INNER bound (the true range
contains it). Every point it reports is checked exactly (no linearisation, violation <= 0) before it is accepted.
  inner close to outer -> the outer range is nearly exact: the set is genuinely that large
  inner much smaller   -> the outer range is mostly linearisation slack: a tighter formulation can shrink it
Search, for one target (a centre coordinate and a direction):
  0. exact LP at COLMAP's rotations (delta = 0): maximise the target over centres and points (= the fixed-rotation
     range, already a feasible point of F(eps)).
  1. repeat: LP in the step (centres and points within +-tau of the current point, rotation steps D_i within +-rho per
     component, R_i <- R_i Exp(D_i)); each window row linearised in D_i around the current point and tightened by the
     largest linearisation error over the step, so any LP solution is exactly feasible (checked). Accept if the target
     improves; stop after --iters steps or when the gain stays below --min-gain.
Writes <out>/inner_<scheme>_eps<eps>.json, checkpoint <out>/inner_<scheme>_eps<eps>.ranges.jsonl (a rerun skips
solved targets)."""
import os, json, time, argparse, numpy as np
from multiprocessing import Pool
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from geom import Scene, registration_order, box_normals
from colmap_io import read_model
from known_rotation import rot_slack

ZMIN = 1e-3


def setup(a):
    _, imgs, _ = read_model(a.model)
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    cnt = {}
    for i in cams:
        for k in sc.det[i]:
            cnt[k] = cnt.get(k, 0) + 1
    L = sorted(k for k, c in cnt.items() if c >= 2)
    pos = {k: m for m, k in enumerate(L)}
    cam, pt, N = [], [], []
    for n_, i in enumerate(cams):
        for k, xs in sc.det[i].items():
            if k not in pos:
                continue
            for xn, e in zip(xs, sc.eps_list(i, k, a.eps, a.scheme)):
                cam.append(n_); pt.append(pos[k])
                N.append(np.vstack([box_normals(xn, sc.f[i], e), [0, 0, -1.0]]))
    J = json.load(open(a.rot))
    lo = np.zeros((len(cams), 3)); hi = np.zeros((len(cams), 3))
    for n_, i in enumerate(cams[1:], 1):
        r = J["cameras"][sc.imgs[i].name]
        lo[n_], hi[n_] = r["lo"], r["hi"]
    return dict(names=[sc.imgs[i].name for i in cams], cam=np.array(cam), pt=np.array(pt), N=np.array(N),
                h=np.tile([0, 0, 0, 0, -ZMIN], (len(cam), 1)).astype(float),
                Rhat=np.array([sc.pose(i)[0] for i in cams]), C0=np.array([sc.pose(i)[1] for i in cams]),
                X0=np.array([sc.point(k) for k in L]), lo=lo, hi=hi, x2=sc.x2, nL=len(L))


def violation(D, R, C, X):
    """largest exact row violation (row units) of every detection at (R, C, X)."""
    v = X[D["pt"]] - C[D["cam"]]
    q = np.einsum("nab,nb->na", R[D["cam"]], v)
    return float(np.max(np.einsum("nrb,nb->nr", D["N"], q) - D["h"]))


def rot_ok(D, R, tol=1e-9):
    d = Rotation.from_matrix(np.einsum("nba,nbc->nac", D["Rhat"][1:], R[1:])).as_rotvec()
    return bool(np.all(d >= D["lo"][1:] - tol) and np.all(d <= D["hi"][1:] + tol)), d


def step_lp(D, R, C, X, target, sg, tau, rho, first, limit, margin):
    """one LP: maximise sg * target over the step (first: exact LP at fixed rotations, no trust region)."""
    nc, nL = len(D["names"]), D["nL"]
    nC, nX = 3 * (nc - 1), 3 * nL
    nv = nC + nX + (0 if first else nC)
    cam, pt = D["cam"], D["pt"]
    G = np.einsum("nrb,nbc->nrc", D["N"], R[cam])                    # row vectors n^T R (unit)
    nrow = G.shape[0] * 5
    rows = np.repeat(np.arange(nrow), 3)
    Gf = G.reshape(nrow, 3)
    cr = np.repeat(cam, 5); pr = np.repeat(pt, 5)
    ri, ci, vv = [rows], [(nC + 3 * pr[:, None] + np.arange(3)).ravel()], [Gf.ravel()]
    mov = cr > 0                                                      # camera 1: fixed (gauge)
    rr = np.repeat(np.flatnonzero(mov), 3)
    ri.append(rr); ci.append((3 * (cr[mov] - 1)[:, None] + np.arange(3)).ravel()); vv.append(-Gf[mov].ravel())
    b = D["h"].ravel().copy() - margin                                # strictly inside: LP tolerance cannot push a row out
    if not first:
        vcur = np.repeat(X[pt] - C[cam], 5, axis=0)
        ri.append(rr); ci.append((nC + nX + 3 * (cr[mov] - 1)[:, None] + np.arange(3)).ravel())
        vv.append(np.cross(vcur[mov], Gf[mov]).ravel())
        th, dmax = np.sqrt(3) * rho, 2 * np.sqrt(3) * tau
        b[mov] -= rot_slack(th, dmax, np.linalg.norm(vcur[mov], axis=1))
    A = sparse.csr_matrix((np.concatenate(vv), (np.concatenate(ri), np.concatenate(ci))), shape=(nrow, nv))
    bnd = []
    for n_ in range(1, nc):
        for d in range(3):
            if n_ == 1 and d == 0:
                bnd.append((D["x2"], D["x2"]))                       # scale gauge
            elif first:
                bnd.append((None, None))
            else:
                bnd.append((C[n_, d] - tau, C[n_, d] + tau))
    bnd += [(None, None)] * nX if first else [(x - tau, x + tau) for x in X.ravel()]
    if not first:
        dcur = rot_ok(D, R)[1]
        for n_ in range(1, nc):
            for d in range(3):
                bnd.append((max(-rho, D["lo"][n_, d] - dcur[n_ - 1, d]), min(rho, D["hi"][n_, d] - dcur[n_ - 1, d])))
    c = np.zeros(nv); c[target] = -sg
    res = linprog(c, A_ub=A, b_ub=b, bounds=bnd, method="highs-ipm", options={"time_limit": limit})
    if res.status != 0:
        return None
    x = res.x
    Cn = C.copy(); Cn[1:] = x[:nC].reshape(-1, 3)
    Xn = x[nC:nC + nX].reshape(-1, 3)
    Rn = R.copy()
    if not first:
        Rn[1:] = np.einsum("nab,nbc->nac", R[1:], Rotation.from_rotvec(x[nC + nX:].reshape(-1, 3)).as_matrix())
    return Rn, Cn, Xn


_D = {}


def _init(D, args):
    _D.update(D=D, a=args)


def _search(task):
    j, sg = task
    D, a = _D["D"], _D["a"]
    t0 = time.time()
    R, C, X = D["Rhat"].copy(), D["C0"].copy(), D["X0"].copy()
    s = step_lp(D, R, C, X, j, sg, 0, 0, True, a.lp_time_limit, a.margin)
    if s is None or violation(D, *s) > 0:
        return dict(j=j, sg=sg, start=None, value=None, iters=0, seconds=time.time() - t0)
    R, C, X = s
    val = start = C[1:].ravel()[j]
    rho0 = np.radians(a.rho_deg)
    tau, rho, it, slow = a.tau, rho0, 0, 0
    while it < a.iters and slow < 3:
        it += 1
        cand = None
        for _ in range(4):                                           # backtracking: halve the step
            s = step_lp(D, R, C, X, j, sg, tau, rho, False, a.lp_time_limit, a.margin)
            if s is not None and violation(D, *s) <= 0 and rot_ok(D, s[0])[0]:
                cand = s
                break
            tau, rho = tau / 2, rho / 2
        if cand is None:
            break
        nv_ = cand[1][1:].ravel()[j]
        gain = sg * (nv_ - val)
        if gain > 0:
            R, C, X = cand
            val = nv_
        if gain < a.min_gain:
            # stuck at the edge: the windows are tightened by the linearisation error, which is proportional to
            # rho * tau; a smaller rotation step tightens them less, so the point can move again
            slow += 1
            rho /= 4
        else:
            slow, rho = 0, min(2 * rho, rho0)
    d = rot_ok(D, R)[1]
    return dict(j=j, sg=sg, start=float(start), value=float(val), iters=it, max_violation=violation(D, R, C, X),
                max_delta_deg=float(np.degrees(np.abs(d).max())), seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rot", required=True, help="rotation bounds json (rotation_bounds.py): the rotation box assumed")
    ap.add_argument("--outer", default=None, help="known_rotation.py --rot json: outer ranges, for comparison")
    ap.add_argument("--n-cams", type=int, default=30)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--scheme", default="mult", choices=["fixed", "mult", "add", "lev"])
    ap.add_argument("--tau", type=float, default=0.05, help="trust region on centres and points per step (gauge units)")
    ap.add_argument("--rho-deg", type=float, default=0.2, help="trust region on each rotation component per step (deg)")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--min-gain", type=float, default=1e-4)
    ap.add_argument("--margin", type=float, default=1e-6,
                    help="every row tightened by this (row units, window ~1e-2) so the solver's tolerance cannot make a "
                         "reported point infeasible; accepted points have exact violation <= 0")
    ap.add_argument("--targets", type=int, default=-1, help="number of cameras to do (-1: all)")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--lp-time-limit", type=float, default=1800)
    ap.add_argument("--out", default="results_inner")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T0 = time.time()
    D = setup(a)
    nc = len(D["names"])
    print("%d cameras, %d points, %d detections; scheme %s eps %g; rotation box |delta| max %.2f deg (setup %.0fs)"
          % (nc, D["nL"], len(D["cam"]), a.scheme, a.eps, np.degrees(np.abs(np.r_[D["lo"], D["hi"]]).max()), time.time() - T0),
          flush=True)
    print("COLMAP's solution: largest exact row violation %.2e (<= 0: feasible)" % violation(D, D["Rhat"], D["C0"], D["X0"]), flush=True)
    todo_c = range(1, nc) if a.targets < 0 else range(1, 1 + a.targets)
    tasks = [(3 * (n_ - 1) + d, sg) for n_ in todo_c for d in range(3) if not (n_ == 1 and d == 0) for sg in (1, -1)]
    tag = "inner_%s_eps%g" % (a.scheme, a.eps)
    ckpt = os.path.join(a.out, tag + ".ranges.jsonl")
    done = {}
    if os.path.exists(ckpt):
        for line in open(ckpt):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("value") is not None:
                done[(r["j"], r["sg"])] = r
    todo = [t for t in tasks if t not in done]
    print("%d targets (%d already in %s) on %d processes" % (len(tasks), len(tasks) - len(todo), os.path.basename(ckpt), a.procs), flush=True)
    with open(ckpt, "a") as f, Pool(a.procs, initializer=_init, initargs=(D, a)) as p:
        for n, r in enumerate(p.imap_unordered(_search, todo), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            done[(r["j"], r["sg"])] = r
            print("  %3d / %d  %s %s%s: fixed-R %s -> inner %s  (%d steps, max |delta| %s deg, %.0fs)"
                  % (n, len(todo), D["names"][r["j"] // 3 + 1], "xyz"[r["j"] % 3], "+" if r["sg"] > 0 else "-",
                     "%.4f" % r["start"] if r["start"] is not None else "n/a", "%.4f" % r["value"] if r["value"] is not None else "n/a",
                     r["iters"], "%.2f" % r["max_delta_deg"] if "max_delta_deg" in r else "n/a", r["seconds"]), flush=True)
    outer = json.load(open(a.outer))["centre_ranges"] if a.outer else {}
    res, rat_o, rat_f = {}, [], []
    for n_ in todo_c:
        nm = D["names"][n_]
        e = {}
        for d in range(3):
            if n_ == 1 and d == 0:
                continue
            mx, mn = done.get((3 * (n_ - 1) + d, 1)), done.get((3 * (n_ - 1) + d, -1))
            if not (mx and mn and mx.get("value") is not None and mn.get("value") is not None):
                continue
            wi, wf = mx["value"] - mn["value"], mx["start"] - mn["start"]
            e["xyz"[d]] = dict(inner=[mn["value"], mx["value"]], fixed_R=[mn["start"], mx["start"]], inner_width=wi, fixed_R_width=wf)
            if nm in outer:
                wo = outer[nm]["hi"][d] - outer[nm]["lo"][d]
                e["xyz"[d]].update(outer=[outer[nm]["lo"][d], outer[nm]["hi"][d]], outer_width=wo)
                if wo > 1e-9 and np.isfinite(wo):
                    rat_o.append(wi / wo)
            if wf > 1e-9:
                rat_f.append(wi / wf)
        res[nm] = e
    W = [v["inner_width"] for e in res.values() for v in e.values()]
    print("inner width: median %.4f over %d ranges; inner / fixed-R median %.2f; inner / outer median %s"
          % (np.median(W) if W else np.nan, len(W), np.median(rat_f) if rat_f else np.nan,
             "%.2f (range %.2f-%.2f)" % (np.median(rat_o), min(rat_o), max(rat_o)) if rat_o else "n/a"), flush=True)
    path = os.path.join(a.out, tag + ".json")
    json.dump(dict(settings=vars(a), ranges=res, seconds=round(time.time() - T0)), open(path, "w"), indent=1)
    print("-> %s (%.0fs)" % (path, time.time() - T0))


if __name__ == "__main__":
    main()
