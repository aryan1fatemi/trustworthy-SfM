"""Joint center region of a few cameras with rotations UNKNOWN (R_i = R_COLMAP,i Exp(delta_i), delta_i in the +-2 deg box),
chair spiral 30, windows eps_ik = max(3, 1.5 r_ik) px, all points unknown.

    python joint_center_rot.py --test                     (time one outer LP and one inner search, then stop)
    python joint_center_rot.py --procs 8                  (both parts; checkpointed, a rerun skips finished tasks)
    python joint_center_rot.py --part outer --procs 8

F = {(delta, C, X) : every detection inside its window, depth > z_min, delta_i in its box}; gauge camera 22 = origin
(rotation fixed), x of camera 20's center = -1. For camera j the joint center region is
    P_j = { c : there exist rotations, the other centers and all points with (delta, C, X) in F and C_j = c }.
F is not convex (rotations enter bilinearly), so P_j need not be convex. For each unit direction d:
    outer:  h_out(d) >= max { d . C_j : F }  from the linearised LP of known_rotation.py --rot (slack covers the
            linearisation error, so it is a valid upper bound)    ->  P_out = intersection of { c : d . c <= h_out(d) }
            contains P_j (it contains the convex hull of P_j).
    inner:  c_d = C_j of a scene found by the inner search of inner_bound.py with objective d . C_j; every accepted scene
            is checked exactly (violation <= 0, rotations in the box), so c_d is in P_j.
            P_in = convex hull of the c_d. Points of P_in are NOT proven to lie in P_j (P_j may be non-convex);
            only the c_d themselves are.  d . c_d <= max d . C_j <= h_out(d).
Lengths in scene units (1 gauge unit = 1.1698). Writes joint_center_rot.json (checkpoint joint_center_rot.jsonl)."""
import os, sys, json, time, argparse, numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
SRC = os.environ.get("JOINT_SETS_SRC", r"C:\Users\fatem\COLMAP\nerf_synthetic\joint_sets")
sys.path.insert(0, SRC)
from geom import Scene, registration_order
from colmap_io import read_model
from known_rotation import build
import inner_bound as ib

S = 1.169788407255108
HERE = os.path.dirname(os.path.abspath(__file__))


def directions(n_extra=16):
    D = [np.array(v, float) for v in
         [(1, 0, 0), (0, 1, 0), (0, 0, 1)] + [(a, b, 0) for a in (1, -1) for b in (1, -1)] +
         [(a, 0, b) for a in (1, -1) for b in (1, -1)] + [(0, a, b) for a in (1, -1) for b in (1, -1)] +
         [(a, b, c) for a in (1, -1) for b in (1, -1) for c in (1, -1)]]
    D += [-d for d in D[:3]]
    g = np.pi * (3 - np.sqrt(5))                                  # Fibonacci sphere
    for k in range(n_extra):
        z = 1 - 2 * (k + 0.5) / n_extra; r = np.sqrt(1 - z * z)
        D.append(np.array([r * np.cos(g * k), r * np.sin(g * k), z]))
    return [d / np.linalg.norm(d) for d in D]


def load_rot(path, sc, cams, rot_D=0.5):
    """same rotation model as known_rotation.py --rot (box, theta, D bound)."""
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
    cols = _W["cols"][cam]
    c = np.zeros(_W["A"].shape[1]); c[cols] = -d
    t = time.time()
    r = linprog(c, A_ub=_W["A"], b_ub=_W["b"], bounds=_W["bounds"], method="highs-ipm",
                options={"time_limit": _W["a"].lp_time_limit})
    ok = r.status == 0
    return dict(part="outer", cam=cam, k=k, d=list(d), h=(S * -r.fun if ok else None), seconds=time.time() - t)


def _inner(task):
    """inner_bound._search with the objective d . C_j instead of one coordinate."""
    cam, k, d = task
    D, a = _W["D"], _W["a"]
    n_ = D["names"].index(cam)
    tgt = [3 * (n_ - 1) + q for q in range(3)]
    obj = lambda C: float(d @ C[n_])
    t0 = time.time()
    R, C, X = D["Rhat"].copy(), D["C0"].copy(), D["X0"].copy()
    s = ib.step_lp(D, R, C, X, tgt, np.array(d), 0, 0, True, a.lp_time_limit, a.margin)
    if s is None or ib.violation(D, *s) > 0:
        return dict(part="inner", cam=cam, k=k, d=list(d), c=None, seconds=time.time() - t0)
    R, C, X = s
    c_fix = C[n_].copy()
    val = obj(C)
    rho0 = np.radians(a.rho_deg)
    tau, rho, it, slow = a.tau, rho0, 0, 0
    while it < a.iters and slow < 3:
        it += 1
        cand = None
        for _ in range(4):
            s = ib.step_lp(D, R, C, X, tgt, np.array(d), tau, rho, False, a.lp_time_limit, a.margin)
            if s is not None and ib.violation(D, *s) <= 0 and ib.rot_ok(D, s[0])[0]:
                cand = s
                break
            tau, rho = tau / 2, rho / 2
        if cand is None:
            break
        gain = obj(cand[1]) - val
        if gain > 0:
            R, C, X = cand
            val = obj(C)
        if gain < a.min_gain:
            slow += 1; rho /= 4
        else:
            slow, rho = 0, min(2 * rho, rho0)
    dl = ib.rot_ok(D, R)[1]
    return dict(part="inner", cam=cam, k=k, d=list(d), c=(S * C[n_]).tolist(), c_fixed_R=(S * c_fix).tolist(),
                iters=it, max_violation=ib.violation(D, R, C, X), max_delta_deg=float(np.degrees(np.abs(dl).max())),
                seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=r"C:\Users\fatem\COLMAP\nerf_synthetic\chair\chair_spiral30")
    ap.add_argument("--model", default=None)
    ap.add_argument("--rot", default=os.path.join(HERE, "..", "colmapR_rotbox2deg_mult_eps3",
                                                  "chair_spiral30_COLMAP_results_exhaustive_rotation_bounds.json"))
    ap.add_argument("--cams", nargs="+", default=["21.png", "13.png", "2.png"])
    ap.add_argument("--extra", type=int, default=16)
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
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    a.model = a.model or os.path.join(a.scene, "COLMAP results exhaustive")
    os.makedirs(a.out, exist_ok=True)
    T0 = time.time()
    _, imgs, _ = read_model(a.model)
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    name = {sc.imgs[i].name: i for i in cams}
    rot = load_rot(a.rot, sc, cams)
    A, b, bounds, L, ci, nC, _ = build(sc, cams, a.eps, a.scheme, 1e-3, rot)
    Dn = ib.setup(a)
    gp, _ = sc.gt_in_gauge(sc.load_gt(), cams, [])
    W = dict(A=A, b=b, bounds=bounds, D=Dn, a=a, cols={c: [3 * ci[name[c]] + q for q in range(3)] for c in a.cams})
    dirs = directions(a.extra)
    print("outer LP: %d rows, %d unknowns; %d directions x %d cameras (setup %.0fs)"
          % (A.shape[0], A.shape[1], len(dirs), len(a.cams), time.time() - T0), flush=True)
    if a.test:
        _init(W)
        r = _outer((a.cams[0], 0, dirs[0])); print("one outer LP: %.0fs, h = %s" % (r["seconds"], r["h"]), flush=True)
        r = _inner((a.cams[0], 0, dirs[0])); print("one inner search: %.0fs, %d steps, c = %s" % (r["seconds"], r.get("iters", 0), r["c"]))
        return
    parts = ["outer", "inner"] if a.part == "both" else [a.part]
    ckpt = os.path.join(a.out, "joint_center_rot.jsonl")
    done = {}
    if os.path.exists(ckpt):
        for line in open(ckpt):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("h") is not None or r.get("c") is not None:
                done[(r["part"], r["cam"], r["k"])] = r
    with open(ckpt, "a") as f, Pool(a.procs, initializer=_init, initargs=(W,)) as p:
        for part in parts:
            todo = [(c, k, d) for c in a.cams for k, d in enumerate(dirs) if (part, c, k) not in done]
            print("%s: %d tasks (%d done before)" % (part, len(todo), len(a.cams) * len(dirs) - len(todo)), flush=True)
            fn = _outer if part == "outer" else _inner
            for n, r in enumerate(p.imap_unordered(fn, todo), 1):
                f.write(json.dumps(r) + "\n"); f.flush()
                done[(part, r["cam"], r["k"])] = r
                print("  %s %3d / %d  %s dir %2d  %s  (%.0fs, elapsed %.0fs)"
                      % (part, n, len(todo), r["cam"], r["k"], "ok" if (r.get("h") is not None or r.get("c") is not None)
                         else "FAILED", r["seconds"], time.time() - T0), flush=True)
    out = {}
    for c in a.cams:
        o = [done[("outer", c, k)] for k in range(len(dirs)) if ("outer", c, k) in done]
        i = [done[("inner", c, k)] for k in range(len(dirs)) if ("inner", c, k) in done]
        out[c] = dict(gt=(S * gp[name[c]][1]).tolist(), colmap=(S * sc.pose(name[c])[1]).tolist(),
                      outer=dict(dirs=[r["d"] for r in o], h=[r["h"] for r in o]),
                      inner=dict(dirs=[r["d"] for r in i], c=[r["c"] for r in i], c_fixed_R=[r["c_fixed_R"] for r in i],
                                 max_delta_deg=[r["max_delta_deg"] for r in i]))
    path = os.path.join(a.out, "joint_center_rot.json")
    json.dump(out, open(path, "w"), indent=1)
    print("-> %s (%.0fs)" % (path, time.time() - T0))


if __name__ == "__main__":
    main()
