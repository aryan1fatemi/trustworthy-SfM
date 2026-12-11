"""How often is a COLMAP detection faulty, and how Gaussian is the rest? Evaluation with GT only (never an input of raim.py).
    tri    every track triangulated with the GT cameras (least squares), error = detection - reprojection
    depth  every track's point from the GT depth maps (median over views), same error
A detection is counted as faulty when its error exceeds a threshold (px). tri misses faults along the epipolar line of
2-view tracks; depth also counts wrong depth lookups: together a range.      python fault_rate.py"""
import json, numpy as np
from geom import Scene, registration_order
from colmap_io import read_model
OUT = {}
for name, S, M in (("lego", "../lego_work/lego_spiral30", "COLMAP results fixedK"), ("chair", "../chair/chair_spiral30", "COLMAP results exhaustive")):
    M = S + "/" + M; im = read_model(M)[1]; cams = registration_order(S, im, 30, M); sc = Scene(S, M, cams)
    L = sorted({k for i in cams for k in sc.det[i]})
    gp, Xd = sc.gt_in_gauge(sc.load_gt(), cams, L); f = np.array(sc.f[cams[0]])
    e = {"tri": [], "depth": []}
    for k in L:
        o = [(gp[i][0], gp[i][1], np.array(x)) for i in cams if k in sc.det[i] for x in sc.det[i][k]]
        pr = lambda X: np.array([(R @ (X - C))[:2] / (R @ (X - C))[2] for R, C, _ in o])
        x = np.array([u for _, _, u in o])
        A = np.concatenate([[R[0] - u[0] * R[2], R[1] - u[1] * R[2]] for R, C, u in o]); b = np.concatenate([[(R[0] - u[0] * R[2]) @ C, (R[1] - u[1] * R[2]) @ C] for R, C, u in o])
        X = np.linalg.lstsq(A, b, rcond=None)[0]
        for _ in range(10):
            J = []
            for R, C, _u in o:
                q = R @ (X - C); J += [(R[0] - q[0] / q[2] * R[2]) / q[2], (R[1] - q[1] / q[2] * R[2]) / q[2]]
            X = X + np.linalg.lstsq(np.array(J), (x - pr(X)).ravel(), rcond=None)[0]
        e["tri"] += list(np.abs((x - pr(X)) * f).max(1))
        if k in Xd:
            e["depth"] += list(np.abs((x - pr(Xd[k])) * f).max(1))
    OUT[name] = {m: dict(detections=len(v), median_px=float(np.median(v)), **{"rate_over_%g_px" % t: float(np.mean(np.array(v) > t)) for t in (3, 5, 10)}) for m, v in e.items()}
    print(name, json.dumps(OUT[name]))
json.dump(OUT, open("results/fault_rate.json", "w"), indent=1)
