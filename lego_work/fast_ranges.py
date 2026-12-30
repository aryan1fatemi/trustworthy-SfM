"""Solve the range LPs of js_local/known_rotation.py with schur_lp.py and write them into its checkpoint file, so that
the unchanged known_rotation.py (same arguments) only has to read them and write its json.

    python fast_ranges.py --out out_lego_spiral30/fixedR                                   (rotations fixed)
    python fast_ranges.py --out out_lego_spiral30/rot --rot <..._rotation_bounds.json>      (rotations unknown)
    ... --joint 60     also the joint 3D set of 60 of the 500 points: 42 support directions each -> joint_points.json
Values written are the dual (outer) bounds. LPs schur_lp.py does not finish are left out; known_rotation.py then
solves them with HiGHS. LPs already in the checkpoint from HiGHS are re-solved and compared, not overwritten."""
import os, sys, json, time, argparse
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "js_local")]
from geom import Scene, registration_order, run_name
from colmap_io import read_model
from known_rotation import build
from schur_lp import SchurLP

SCENE = os.path.join(HERE, "lego_spiral30"); MODEL = os.path.join(SCENE, "COLMAP results fixedK")


def setup(rotfile, eps=3.0, scheme="mult"):
    """the LP exactly as known_rotation.main builds it, plus COLMAP's solution as the start."""
    _, im, _ = read_model(MODEL)
    cams = registration_order(SCENE, im, 30, MODEL)
    sc = Scene(SCENE, MODEL, cams)
    rot = None
    if rotfile:
        J = json.load(open(rotfile)); by = {sc.imgs[i].name: i for i in cams}
        box = {by[n]: (r["lo"], r["hi"]) for n, r in J["cameras"].items()}
        th = {by[n]: r["theta"] for n, r in J["cameras"].items()}
        Dc = {by[n]: v for n, v in J["D_cam"].items() if n in by}; Dt = {int(k): v for k, v in J["D_track"].items()}
        fin = lambda v: v if v is not None and np.isfinite(v) else ROT_D
        rot = (box, th, lambda i, k: fin(Dc.get(i)) + fin(Dt.get(k)))
    A, b, bounds, L, ci, nC, _ = build(sc, cams, eps, scheme, 1e-3, rot)
    x0 = np.concatenate([sc.pose(i)[1] for i in cams[1:]] + [sc.point(k) for k in L] + ([np.zeros(3 * len(ci))] if rot else []))
    return sc, cams, A, b, bounds, L, ci, nC, x0


def directions(n_extra=16):                       # copied from chair .../joint_center.py (42 directions)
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


_S = None


def _init(rotfile, rd):
    global _S, ROT_D
    ROT_D = rd
    _, _, A, b, bounds, L, _, nC, x0 = setup(rotfile)
    _S = SchurLP(A, b, bounds, nC, len(L), x0)


def _solve(t):
    key, cols, d = t
    o = np.zeros(_S.n); o[cols] = d
    t0 = time.time()
    with np.errstate(all="ignore"):               # numpy 2.0 + Accelerate raises spurious matmul flags on Apple chips
        r = _S.maximize(o)
    if r is None:
        return key, None, None, time.time() - t0
    return key, float(r[0]), r[1][cols].tolist(), time.time() - t0


def main():
    global ROT_D
    ap = argparse.ArgumentParser()
    ap.add_argument("--rot"); ap.add_argument("--out", required=True)
    ap.add_argument("--points", type=int, default=500); ap.add_argument("--joint", type=int, default=0)
    ap.add_argument("--joint-ids", type=int, nargs="*", default=None)
    ap.add_argument("--procs", type=int, default=10); ap.add_argument("--rot-D", type=float, default=0.5)
    a = ap.parse_args()
    ROT_D = a.rot_D
    sc, cams, A, b, bounds, L, ci, nC, _ = setup(a.rot)
    nP = nC + 3 * len(L); pos = {k: m for m, k in enumerate(L)}
    pts = sorted(np.random.default_rng(0).choice(L, a.points, replace=False).tolist())      # = known_rotation.py
    cols = [j for j in range(nC) if bounds[j][0] is None or bounds[j][0] != bounds[j][1]]
    cols += [nC + 3 * pos[k] + d for k in pts for d in range(3)] + (list(range(nP, A.shape[1])) if a.rot else [])
    os.makedirs(a.out, exist_ok=True)
    ck = os.path.join(a.out, "%s_known_rotation_%dcams_mult_eps3%s.ranges.jsonl" % (run_name(SCENE, MODEL), len(cams), "_rot" if a.rot else ""))

    def read(p):
        e = {}
        for l in open(p) if os.path.exists(p) else []:
            try:
                j, sg, v, _t = json.loads(l); e[(j, sg)] = v
            except ValueError:
                pass
        return e
    done, ref = read(ck), read(os.path.join(a.out, "highs_reference.jsonl"))     # ref: a partial run of plain HiGHS
    tasks = [(("r", j, sg), [j], np.array([-float(sg)])) for j in cols for sg in (1, -1)
             if (j, sg) not in done or (j, sg) in ref]
    D = directions(); J = {}
    jp = a.joint_ids or (sorted(np.random.default_rng(1).choice(pts, a.joint, replace=False).tolist()) if a.joint else [])
    for k in jp:
        J[k] = dict(dirs=[], h=[], argmax=[], colmap=sc.point(k).tolist())
        tasks += [(("j", k, n), [nC + 3 * pos[k] + q for q in range(3)], d) for n, d in enumerate(D)]
    print("%d rows, %d unknowns; %d LPs on %d processes" % (A.shape[0], A.shape[1], len(tasks), a.procs), flush=True)
    t0 = time.time(); diffs, failed, times = [], 0, []
    with open(ck, "a") as f, Pool(a.procs, initializer=_init, initargs=(a.rot, a.rot_D)) as p:
        if done:
            f.write("\n")                         # the stopped HiGHS run may have left half a line
        for n, (key, v, x, dt) in enumerate(p.imap_unordered(_solve, tasks), 1):
            times.append(dt)
            if v is None:
                failed += 1
            elif key[0] == "r":
                v = -key[2] * v
                if key[1:] in ref:
                    diffs.append(abs(v - ref[key[1:]]))
                else:
                    f.write(json.dumps([key[1], key[2], v, dt]) + "\n")
            else:
                J[key[1]]["dirs"].append(D[key[2]].tolist()); J[key[1]]["h"].append(v); J[key[1]]["argmax"].append(x)
            if n % 300 == 0:
                f.flush(); print("  %d / %d (%.0fs), unfinished %d" % (n, len(tasks), time.time() - t0, failed), flush=True)
    print("done: %d LPs in %.0fs (mean %.2fs per LP); unfinished %d" % (len(tasks), time.time() - t0, np.mean(times), failed))
    if diffs:
        print("check against HiGHS: %d LPs solved by both, largest difference %.1e" % (len(diffs), max(diffs)))
    if J:
        json.dump(J, open(os.path.join(a.out, "joint_points.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
