"""Joint pose region (center and rotation together) of a few cameras, rotations unknown, heuristic inner part.

    python joint_pose_rot.py --scene ... --model ... --rot <rotation_bounds.json> --cams 21.png 13.png 2.png --procs 32

Set F = {(delta, C, X) : every detection inside its window eps_ik, depth > z_min, delta_i in its box}, rotations
R_i = R_COLMAP,i Exp(delta_i); gauge: first registered camera = origin with R fixed, x of the second's center fixed.
Joint pose region of camera j:  Q_j = { (c, e) : some (delta, C, X) in F has C_j = c, delta_j = e }  (subset of R^6).
Coordinates of the 6-vector:  u = (C_j [gauge units], delta_j / s_rot)  with s_rot = --rot-scale-deg (default 2 deg).
For each unit direction d in R^6:
  outer  h_out(d) >= max { d . u : F }     linearised LP of known_rotation.py --rot (valid upper bound)
         -> Q_out = intersection of { u : d . u <= h_out(d) } contains Q_j  (guaranteed under the assumptions)
  inner  u_d = (C_j, delta_j / s_rot) of one scene found by a trust-region search (inner_bound.py steps) that
         increases d . u; every accepted scene is checked exactly (all rows violation <= 0, all rotations in their box),
         so u_d is in Q_j.  The search is local (heuristic): d . u_d is a lower bound on max d . u, not the maximum.
         The convex hull of the u_d is NOT proven to lie in Q_j (F is not convex).
Directions: 42 center-only (the delta part 0; same as joint_center.py), 6 rotation axes, 36 center-rotation pairs
(+-e_C_a +- e_delta_b), --random random 6D directions.
Writes <out>/joint_pose_rot.json, checkpoint <out>/joint_pose_rot.jsonl (a rerun skips finished tasks)."""
import os, json, time, argparse, numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
from geom import Scene, registration_order
from colmap_io import read_model
from known_rotation import build
import inner_bound as ib


def center_dirs(n_extra=16):
    D = [np.array(v, float) for v in
         [(1, 0, 0), (0, 1, 0), (0, 0, 1)] + [(a, b, 0) for a in (1, -1) for b in (1, -1)] +
         [(a, 0, b) for a in (1, -1) for b in (1, -1)] + [(0, a, b) for a in (1, -1) for b in (1, -1)] +
         [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]]
    D += [-d for d in D[:3]]
    g = np.pi * (3 - np.sqrt(5))
    for k in range(n_extra):
        z = 1 - 2 * (k + 0.5) / n_extra; r = np.sqrt(1 - z * z)
        D.append(np.array([r * np.cos(g * k), r * np.sin(g * k), z]))
    return [d / np.linalg.norm(d) for d in D]


def pose_dirs(n_random, seed=0):
    D = [np.r_[d, np.zeros(3)] for d in center_dirs()]
    for b in range(3):
        for s in (1, -1):
            D.append(np.r_[np.zeros(3), s * np.eye(3)[b]])
    for a in range(3):
        for b in range(3):
            for s1 in (1, -1):
                for s2 in (1, -1):
                    D.append(np.r_[s1 * np.eye(3)[a], s2 * np.eye(3)[b]])
    rng = np.random.default_rng(seed)
    D += list(rng.standard_normal((n_random, 6)))
    return [d / np.linalg.norm(d) for d in D]


def load_rot(path, sc, cams, rot_D=0.5):
    """same rotation model as known_rotation.py --rot."""
    J = json.load(open(path))
    by_name = {sc.imgs[i].name: i for i in cams}
    box, theta = {}, {}
    for nm, r in J["cameras"].items():
        if nm in by_name:
            box[by_name[nm]], theta[by_name[nm]] = (r["lo"], r["hi"]), r["theta"]
    Dc = {by_name[nm]: v for nm, v in J.get("D_cam", {}).items() if nm in by_name}
    Dt = {int(k): v for k, v in J.get("D_track", {}).items()}
    fin = lambda v: v if v is not None and np.isfinite(v) else rot_D
    return box, theta, lambda i, k: fin(Dc.get(i)) + fin(Dt.get(k))


_W = {}


def _init(W):
    _W.update(W)


def _outer(task):
    cam, k, d = task
    a, sr = _W["a"], _W["sr"]
    c = np.zeros(_W["A"].shape[1])
    c[_W["colsC"][cam]] = -d[:3]
    c[_W["colsR"][cam]] = -d[3:] / sr
    t = time.time()
    r = linprog(c, A_ub=_W["A"], b_ub=_W["b"], bounds=_W["bounds"], method="highs-ipm",
                options={"time_limit": a.lp_time_limit})
    ok = r.status == 0
    u = np.r_[r.x[_W["colsC"][cam]], r.x[_W["colsR"][cam]] / sr].tolist() if ok else None
    return dict(part="outer", cam=cam, k=k, d=list(d), h=(-r.fun if ok else None), u_lin=u, seconds=time.time() - t)


def _inner(task):
    cam, k, d = task
    D, a, sr = _W["D"], _W["a"], _W["sr"]
    n_ = D["names"].index(cam)
    nC, nX = 3 * (len(D["names"]) - 1), 3 * D["nL"]
    tC = [3 * (n_ - 1) + q for q in range(3)]
    tR = [nC + nX + 3 * (n_ - 1) + q for q in range(3)]       # rotation-step columns of step_lp (not the first LP)

    def u_of(R, C):
        return np.r_[C[n_], ib.rot_ok(D, R)[1][n_ - 1] / sr]

    t0 = time.time()
    R, C, X = D["Rhat"].copy(), D["C0"].copy(), D["X0"].copy()
    if np.any(d[:3] != 0):                                     # start: exact LP at COLMAP's rotations (center part)
        s = ib.step_lp(D, R, C, X, tC, d[:3], 0, 0, True, a.lp_time_limit, a.margin)
        if s is not None and ib.violation(D, *s) <= 0:
            R, C, X = s
    if ib.violation(D, R, C, X) > 0:
        return dict(part="inner", cam=cam, k=k, d=list(d), u=None, seconds=time.time() - t0)
    u0 = u_of(R, C)
    val = float(d @ u0)
    rho0 = np.radians(a.rho_deg)
    tau, rho, it, slow = a.tau, rho0, 0, 0
    sg = np.r_[d[:3], d[3:] / sr]
    while it < a.iters and slow < 3:
        it += 1
        cand = None
        for _ in range(4):
            s = ib.step_lp(D, R, C, X, tC + tR, sg, tau, rho, False, a.lp_time_limit, a.margin)
            if s is not None and ib.violation(D, *s) <= 0 and ib.rot_ok(D, s[0])[0]:
                cand = s
                break
            tau, rho = tau / 2, rho / 2
        if cand is None:
            break
        nv = float(d @ u_of(cand[0], cand[1]))
        gain = nv - val
        if gain > 0:
            R, C, X = cand
            val = nv
        if gain < a.min_gain:
            slow += 1; rho /= 4
        else:
            slow, rho = 0, min(2 * rho, rho0)
    return dict(part="inner", cam=cam, k=k, d=list(d), u=u_of(R, C).tolist(), u_start=u0.tolist(), value=val,
                iters=it, max_violation=ib.violation(D, R, C, X), seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rot", required=True)
    ap.add_argument("--cams", nargs="+", default=["21.png", "13.png", "2.png"])
    ap.add_argument("--random", type=int, default=20, help="random 6D directions per camera")
    ap.add_argument("--rot-scale-deg", type=float, default=2.0, help="s_rot: delta is divided by this in u")
    ap.add_argument("--part", default="both", choices=["outer", "inner", "both"])
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--scheme", default="mult")
    ap.add_argument("--n-cams", type=int, default=30)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--rho-deg", type=float, default=0.2)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--min-gain", type=float, default=1e-4)
    ap.add_argument("--margin", type=float, default=1e-6)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--lp-time-limit", type=float, default=1800)
    ap.add_argument("--out", default="results_pose")
    ap.add_argument("--test", action="store_true", help="one outer LP and one inner search, then stop")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T0 = time.time()
    _, imgs, _ = read_model(a.model)
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    name = {sc.imgs[i].name: i for i in cams}
    bad = [c for c in a.cams if c not in name or name[c] == cams[0]]
    if bad:
        raise SystemExit("cameras not usable (unknown or the gauge camera): %s" % bad)
    rot = load_rot(a.rot, sc, cams)
    A, b, bounds, L, ci, nC, _ = build(sc, cams, a.eps, a.scheme, 1e-3, rot)
    nP = nC + 3 * len(L)
    Dn = ib.setup(a)
    sr = np.radians(a.rot_scale_deg)
    W = dict(A=A, b=b, bounds=bounds, D=Dn, a=a, sr=sr,
             colsC={c: [3 * ci[name[c]] + q for q in range(3)] for c in a.cams},
             colsR={c: [nP + 3 * ci[name[c]] + q for q in range(3)] for c in a.cams})
    dirs = pose_dirs(a.random)
    print("%d rows, %d unknowns; %d directions (6D) x %d cameras; setup %.0fs"
          % (A.shape[0], A.shape[1], len(dirs), len(a.cams), time.time() - T0), flush=True)
    if a.test:
        _init(W)
        for k in (0, 45):
            r = _outer((a.cams[0], k, dirs[k])); print("outer dir %d: %.0fs  h %s" % (k, r["seconds"], r["h"]), flush=True)
            r = _inner((a.cams[0], k, dirs[k])); print("inner dir %d: %.0fs  %d steps  d.u %s" % (k, r["seconds"], r.get("iters", 0), r.get("value")), flush=True)
        return
    from scipy.spatial.transform import Rotation
    gt = sc.load_gt()
    gp, _ = sc.gt_in_gauge(gt, cams, []) if gt is not None else ({}, None)
    ckpt = os.path.join(a.out, "joint_pose_rot.jsonl")
    done = {}
    if os.path.exists(ckpt):
        for line in open(ckpt):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("h") is not None or r.get("u") is not None:
                done[(r["part"], r["cam"], r["k"])] = r
    parts = ["outer", "inner"] if a.part == "both" else [a.part]
    with open(ckpt, "a") as f, Pool(a.procs, initializer=_init, initargs=(W,)) as p:
        for part in parts:
            todo = [(c, k, d) for c in a.cams for k, d in enumerate(dirs) if (part, c, k) not in done]
            print("%s: %d tasks (%d done before)" % (part, len(todo), len(a.cams) * len(dirs) - len(todo)), flush=True)
            for n, r in enumerate(p.imap_unordered(_outer if part == "outer" else _inner, todo), 1):
                f.write(json.dumps(r) + "\n"); f.flush()
                done[(part, r["cam"], r["k"])] = r
                print("  %s %3d / %d  %s dir %3d  %s  (%.0fs, elapsed %.0fs)"
                      % (part, n, len(todo), r["cam"], r["k"],
                         "ok" if (r.get("h") is not None or r.get("u") is not None) else "FAILED", r["seconds"],
                         time.time() - T0), flush=True)
    out = dict(settings=vars(a), units="u = (C_j in gauge units, delta_j / s_rot); s_rot = %g deg" % a.rot_scale_deg,
               cameras={})
    for c in a.cams:
        i = name[c]
        e = dict(colmap=np.r_[sc.pose(i)[1], np.zeros(3)].tolist())
        if i in gp:
            dg = Rotation.from_matrix(sc.pose(i)[0].T @ gp[i][0]).as_rotvec()
            e["gt"] = np.r_[gp[i][1], dg / sr].tolist()
        for part in ("outer", "inner"):
            e[part] = [done[(part, c, k)] for k in range(len(dirs)) if (part, c, k) in done]
        if "gt" in e and e["outer"]:
            e["gt_in_outer"] = bool(all(np.dot(r["d"], e["gt"]) <= r["h"] + 1e-9 for r in e["outer"]))
        out["cameras"][c] = e
        print("%s: %d outer, %d inner directions; GT in Q_out: %s" % (c, len(e["outer"]), len(e["inner"]), e.get("gt_in_outer")))
    path = os.path.join(a.out, "joint_pose_rot.json")
    json.dump(out, open(path, "w"), indent=1)
    print("-> %s (%.0fs)" % (path, time.time() - T0))


if __name__ == "__main__":
    main()
