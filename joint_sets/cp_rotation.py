"""Rotation bounds for mccormick_lp.py from split conformal prediction. The exchangeable unit is the SCENE.

Each calibration scene (COLMAP model + GT poses) gives one score, the largest over its cameras and 3 camera axes of
    plain   |rotation error| in deg              -> target bound: the same angle for every camera and axis
    sigma   |rotation error| / BA sigma          -> target bound: score x the target's own BA sigma, per camera and axis
(error relative to the gauge camera: R_gt R_hat^T with the first registered camera at R = I.)
With n calibration scenes and level 1 - alpha the score used is the ceil((n + 1)(1 - alpha))-th smallest. If that exceeds n
the level cannot be reached; the largest score is used and its level n / (n + 1) is reported.
Valid when the target scene is exchangeable with the calibration scenes. The target's GT is never read.

    python cp_rotation.py --calib <lego_spiral30> [<scene>::<model folder> ...] --target <chair_spiral30> --out-dir <dir>
"""
import os
import json
import math
import argparse
import numpy as np
from scipy.spatial.transform import Rotation

from geom import Scene, registration_order
from colmap_io import read_model


def load(scene, results):
    scene, _, model = scene.partition("::")                 # "scene::model folder", or the --results folder in the scene
    model = model or os.path.join(scene, results)
    imgs = read_model(model)[1]
    cams = registration_order(scene, imgs, len(imgs), model)
    if len(cams) != len(imgs):
        raise SystemExit("%s: log lists %d of %d registered cameras" % (scene, len(cams), len(imgs)))
    return Scene(scene, model, cams), cams


def ba_sigma(sc, cams):
    """BA standard deviation of each camera's rotation (camera axes, deg) and centre (gauge units); intrinsics fixed, points marginalised,
    gauge as in geom.py, noise variance from the residuals."""
    ci = {i: m for m, i in enumerate(cams[1:])}
    n = 6 * len(ci)
    by = {}
    for i in cams:
        for k in sc.det[i]:
            by.setdefault(k, []).append(i)
    H, rss, N, npt = np.zeros((n, n)), 0.0, 0, 0
    for k, v in by.items():
        if len(v) < 2:
            continue
        npt += 1
        X, V, W = sc.point(k), np.zeros((3, 3)), np.zeros((n, 3))
        for i in v:
            R, C = sc.pose(i)
            q = R @ (X - C)
            fx, fy = sc.f[i]
            z = q[2]
            J = np.array([[fx / z, 0, -fx * q[0] / z ** 2], [0, fy / z, -fy * q[1] / z ** 2]])
            JX = J @ R
            Q = np.array([[0, -q[2], q[1]], [q[2], 0, -q[0]], [-q[1], q[0], 0]])
            J6 = np.hstack([-J @ Q, -JX])
            for xn in sc.det[i][k]:
                r = np.array([fx, fy]) * (xn - q[:2] / z)
                rss += r @ r
                N += 2
                V += JX.T @ JX
                if i in ci:
                    a = 6 * ci[i]
                    H[a:a + 6, a:a + 6] += J6.T @ J6
                    W[a:a + 6] += J6.T @ JX
        H -= W @ np.linalg.solve(V, W.T)
    keep = [j for j in range(n) if j != 3]                  # x of camera 2's centre: scale gauge
    cov = rss / (N - len(keep) - 3 * npt) * np.linalg.inv(H[np.ix_(keep, keep)])
    sd = np.zeros(n)
    sd[keep] = np.sqrt(np.diag(cov))
    return {i: (np.degrees(sd[6 * m:6 * m + 3]), sd[6 * m + 3:6 * m + 6]) for i, m in ci.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--results", default="COLMAP results exhaustive", help="model folder inside a scene given without ::")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if os.path.realpath(a.target) in [os.path.realpath(c) for c in a.calib]:
        print("WARNING: the target is also a calibration scene (code test only, not CP)")
    scores = {"plain": [], "sigma": []}
    for s in a.calib:
        sc, cams = load(s, a.results)
        gt = sc.load_gt()
        if len(cams) < len(gt):
            print("%s: only %d / %d images registered -> score infinite" % (s, len(cams), len(gt)))
            scores["plain"].append(math.inf); scores["sigma"].append(math.inf)
            continue
        gp = sc.gt_in_gauge(gt, cams, [])[0]
        sd = ba_sigma(sc, cams)
        e = {i: np.degrees(np.abs(Rotation.from_matrix(gp[i][0] @ sc.pose(i)[0].T).as_rotvec())) for i in cams[1:]}
        scores["plain"].append(float(max(e[i].max() for i in e)))
        scores["sigma"].append(float(max((e[i] / sd[i][0]).max() for i in e)))
        print("%s: %d cameras; largest total angle %.3f deg; score plain %.3f deg, sigma %.2f"
              % (sc.scene, len(cams), max(np.linalg.norm(v) for v in e.values()),
                 scores["plain"][-1], scores["sigma"][-1]))
    n = len(a.calib)
    rank = math.ceil((n + 1) * (1 - a.alpha) - 1e-12)
    level = 1 - a.alpha if rank <= n else n / (n + 1)
    if rank > n:
        print("%d calibration scene(s): %.0f%% is not reachable; using the largest score, level %.0f%%"
              % (n, 100 * (1 - a.alpha), 100 * level))
    sc, cams = load(a.target, a.results)
    sd = ba_sigma(sc, cams)
    os.makedirs(a.out_dir, exist_ok=True)
    for kind, v in scores.items():
        q = sorted(v)[min(rank, n) - 1]
        if not math.isfinite(q):
            raise SystemExit("%s: score infinite, no bound" % kind)
        B = {sc.imgs[i].name: (q * sd[i][0] if kind == "sigma" else np.full(3, q)).tolist() for i in cams[1:]}
        json.dump(B, open(os.path.join(a.out_dir, "cp_rot_%s.json" % kind), "w"), indent=1)
        w = np.array(list(B.values()))
        print("cp_rot_%s.json: score %.3f, level %.0f%%; bound per axis median %.3f, max %.3f deg"
              % (kind, q, 100 * level, np.median(w), w.max()))
    json.dump(dict(calib=a.calib, target=a.target, scores=scores, level=level), open(os.path.join(a.out_dir, "cp_scores.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
