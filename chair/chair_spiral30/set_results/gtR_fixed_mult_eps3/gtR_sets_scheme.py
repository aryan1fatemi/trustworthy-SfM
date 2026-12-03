"""Ablation: rotations fixed at the GROUND-TRUTH rotations, otherwise identical to the COLMAP-rotation runs
(windows eps_ik = max(3, 1.5 r_ik) px, all 20825 detections, gauge camera 22 = origin, x of camera 20 = -1).
Exact LP (convex). Computes
  1. per-axis center ranges of all 29 free cameras (172 LPs)
  2. joint center regions of 21.png, 13.png, 2.png (42 directions each), as in ../colmapR_fixed_joint_center
Run in this folder:  python gtR_sets.py --procs 6      -> gtR_sets.json"""
import os, sys, json, time, argparse, numpy as np
from multiprocessing import Pool
from scipy.optimize import linprog
sys.path.insert(0, r"C:\Users\fatem\COLMAP\nerf_synthetic\joint_sets")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "colmapR_fixed_joint_center"))
from geom import Scene, registration_order
from colmap_io import read_model
from known_rotation import build
from joint_center import directions

S = 1.169788407255108
EPS, SCHEME = float(os.environ.get("EPS", 3.0)), os.environ.get("SCHEME", "mult")
HERE = os.path.dirname(os.path.abspath(__file__))
OUTNAME = os.environ.get("OUTNAME", "gtR_sets.json")
SCENE = r"C:\Users\fatem\COLMAP\nerf_synthetic\chair\chair_spiral30"
MODEL = os.path.join(SCENE, "COLMAP results exhaustive")
_W = {}


def _init(A, b, bounds):
    _W.update(A=A, b=b, bounds=bounds)


def _solve(task):
    cols, d, key = task
    c = np.zeros(_W["A"].shape[1]); c[cols] = -np.asarray(d)
    t = time.time()
    r = linprog(c, A_ub=_W["A"], b_ub=_W["b"], bounds=_W["bounds"], method="highs-ipm")
    return key, (-r.fun if r.status == 0 else None), (r.x[cols].tolist() if r.status == 0 else None), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--cams", nargs="+", default=["21.png", "13.png", "2.png"])
    a = ap.parse_args()
    _, imgs, _ = read_model(MODEL)
    cams = registration_order(SCENE, imgs, 30, MODEL)
    sc = Scene(SCENE, MODEL, cams)
    gp, _ = sc.gt_in_gauge(sc.load_gt(), cams, [])
    colmap_pose = sc.pose
    sc.pose = lambda i: (gp[i][0], colmap_pose(i)[1])     # GT rotation (gauge); the LP uses only R from pose()
    A, b, bounds, L, ci, nC, _ = build(sc, cams, EPS, SCHEME, 1e-3, None)
    name = {sc.imgs[i].name: i for i in cams}
    tasks = []
    for i in cams[1:]:
        for q in range(3):
            j = 3 * ci[i] + q
            if bounds[j][0] is not None and bounds[j][0] == bounds[j][1]:
                continue
            for sg in (1, -1):
                tasks.append(([j], [sg], ("axis", sc.imgs[i].name, q, sg)))
    D = directions()
    for c in a.cams:
        for k, d in enumerate(D):
            tasks.append(([3 * ci[name[c]] + q for q in range(3)], d.tolist(), ("dir", c, k)))
    print("%d rows; %d LPs" % (A.shape[0], len(tasks)), flush=True)
    res, t0 = {}, time.time()
    with Pool(a.procs, initializer=_init, initargs=(A, b, bounds)) as p:
        for n, (key, h, x, dt) in enumerate(p.imap_unordered(_solve, tasks), 1):
            res[key] = (h, x)
            if n % 20 == 0:
                print("  %d / %d (%.0fs)" % (n, len(tasks), time.time() - t0), flush=True)
    out = dict(settings="GT rotations, mult eps 3, all detections", centre_ranges={}, joint={})
    for i in cams[1:]:
        nm = sc.imgs[i].name
        lo, hi = [], []
        for q in range(3):
            j = 3 * ci[i] + q
            if bounds[j][0] is not None and bounds[j][0] == bounds[j][1]:
                lo.append(bounds[j][0]); hi.append(bounds[j][0]); continue
            mx, mn = res[("axis", nm, q, 1)][0], res[("axis", nm, q, -1)][0]
            hi.append(mx if mx is not None else np.nan); lo.append(-mn if mn is not None else np.nan)
        g = gp[i][1]
        out["centre_ranges"][nm] = dict(lo=lo, hi=hi, gt=g.tolist(), colmap=colmap_pose(i)[1].tolist(),
                                        gt_inside=bool(np.all((g >= np.array(lo) - 1e-9) & (g <= np.array(hi) + 1e-9))))
    for c in a.cams:
        e = dict(dirs=[], h=[], argmax=[], gt=(S * gp[name[c]][1]).tolist(), colmap=(S * colmap_pose(name[c])[1]).tolist())
        for k, d in enumerate(D):
            h, x = res[("dir", c, k)]
            if h is not None:
                e["dirs"].append(d.tolist()); e["h"].append(S * h); e["argmax"].append((S * np.array(x)).tolist())
        out["joint"][c] = e
    W = [S * (r["hi"][q] - r["lo"][q]) for r in out["centre_ranges"].values() for q in range(3) if r["hi"][q] != r["lo"][q]]
    print("median width %.3f scene units; GT inside %d / %d cameras (%.0fs)"
          % (np.median(W), sum(r["gt_inside"] for r in out["centre_ranges"].values()), len(out["centre_ranges"]), time.time() - t0))
    json.dump(out, open(os.path.join(HERE, OUTNAME), "w"), indent=1)


if __name__ == "__main__":
    main()
