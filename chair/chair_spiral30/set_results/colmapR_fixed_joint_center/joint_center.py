"""Joint center region of a few cameras, rotations fixed at COLMAP's (exact LP, convex set), chair spiral 30.

    python joint_center.py --cams 21.png 13.png 2.png --procs 6

F = {(C, X) : every detection within its window eps_ik = max(3, 1.5 r_ik) px, depth > z_min}, rotations fixed at COLMAP's,
gauge camera 22 at the origin, |x of camera 20| = 1. For camera j, the joint center region
    P_j = { c in R^3 : there exist the other centers and all points with (C, X) in F and C_j = c }
is the projection of F onto C_j: a convex polytope. For each direction d (unit 3-vector), one LP gives
    h(d) = max { d . C_j : (C, X) in F }   and a maximiser c_d (a feasible center).
Outer approximation:  P_out = intersection over d of { c : d . c <= h(d) }  (contains P_j)
Inner approximation:  P_in  = convex hull of the c_d                           (contained in P_j)
Every c in P_in has a completion (other centers and points) with every detection inside its window.
Lengths in scene units (1 gauge unit = 1.1698 scene units). Writes joint_center.json."""
import os, sys, json, time, argparse, numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
sys.path.insert(0, r"C:\Users\fatem\COLMAP\nerf_synthetic\joint_sets")
from geom import Scene, registration_order
from colmap_io import read_model
from known_rotation import build

S = 1.169788407255108
HERE = os.path.dirname(os.path.abspath(__file__))
SCENE = r"C:\Users\fatem\COLMAP\nerf_synthetic\chair\chair_spiral30"
MODEL = os.path.join(SCENE, "COLMAP results exhaustive")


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


_W = {}


def _init(A, b, bounds):
    _W.update(A=A, b=b, bounds=bounds)


def _solve(task):
    cols, d, key = task
    c = np.zeros(_W["A"].shape[1]); c[cols] = -d
    t = time.time()
    r = linprog(c, A_ub=_W["A"], b_ub=_W["b"], bounds=_W["bounds"], method="highs-ipm")
    return key, (-r.fun if r.status == 0 else None), (r.x[cols].tolist() if r.status == 0 else None), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", nargs="+", default=["21.png", "13.png", "2.png"])
    ap.add_argument("--extra", type=int, default=16)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--test", action="store_true", help="time one LP and stop")
    ap.add_argument("--out", default="joint_center.json")
    a = ap.parse_args()
    _, imgs, _ = read_model(MODEL)
    cams = registration_order(SCENE, imgs, 30, MODEL)
    sc = Scene(SCENE, MODEL, cams)
    A, b, bounds, L, ci, nC, _ = build(sc, cams, 3.0, "mult", 1e-3, None)
    gp, _ = sc.gt_in_gauge(sc.load_gt(), cams, [])
    name = {sc.imgs[i].name: i for i in cams}
    D = directions(a.extra)
    tasks = [([3 * ci[name[c]] + q for q in range(3)], d, (c, k)) for c in a.cams for k, d in enumerate(D)]
    print("%d rows, %d unknowns; %d directions x %d cameras = %d LPs" % (A.shape[0], A.shape[1], len(D), len(a.cams), len(tasks)), flush=True)
    if a.test:
        _init(A, b, bounds); print("one LP: %.1fs" % _solve(tasks[0])[3]); return
    out = {c: dict(dirs=[], h=[], argmax=[], gt=(S * gp[name[c]][1]).tolist(), colmap=(S * sc.pose(name[c])[1]).tolist()) for c in a.cams}
    t0 = time.time()
    with Pool(a.procs, initializer=_init, initargs=(A, b, bounds)) as p:
        for n, (key, h, x, dt) in enumerate(p.imap_unordered(_solve, tasks), 1):
            c, k = key
            if h is not None:
                out[c]["dirs"].append(D[k].tolist()); out[c]["h"].append(S * h); out[c]["argmax"].append((S * np.array(x)).tolist())
            print("  %3d / %d  %s dir %2d  %s  (%.0fs, elapsed %.0fs)" % (n, len(tasks), c, k, "ok" if h is not None else "FAILED", dt, time.time() - t0), flush=True)
    json.dump(out, open(os.path.join(HERE, a.out), "w"), indent=1)
    print("-> " + a.out)


if __name__ == "__main__":
    main()
