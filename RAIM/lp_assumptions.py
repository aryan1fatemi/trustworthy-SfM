"""Do the LP's own assumptions hold at the true cameras? Evaluation with GT only.
Windows: is there any 3D point inside all windows of its track (exact feasibility LP per track)? Depth: true / COLMAP's.   python lp_assumptions.py"""
import json, numpy as np
from scipy.optimize import linprog
from geom import Scene, registration_order
from colmap_io import read_model
OUT = {}
for n, S, M in (("lego", "../lego_work/lego_spiral30", "COLMAP results fixedK"), ("chair", "../chair/chair_spiral30", "COLMAP results exhaustive")):
    M = S + "/" + M; im = read_model(M)[1]; cams = registration_order(S, im, 30, M); sc = Scene(S, M, cams)
    gp, _ = sc.gt_in_gauge(sc.load_gt(), cams, []); f = np.array(sc.f[cams[0]]); out = tot = bad = tracks = 0; dep = []
    for k in sorted({k for i in cams for k in sc.det[i]}):
        o = [(i, *gp[i], np.array(x), e) for i in cams if k in sc.det[i] for x, e in zip(sc.det[i][k], sc.eps_list(i, k, 3.0, "mult"))]
        A = np.concatenate([[r[a] - u[a] * r[2] for a in (0, 1)] for _, r, C, u, _ in o]); b = np.concatenate([[(r[a] - u[a] * r[2]) @ C for a in (0, 1)] for _, r, C, u, _ in o])
        X = np.linalg.lstsq(A, b, rcond=None)[0]
        for _ in range(10):
            J, z = [], []
            for _, r, C, u, _ in o:
                q = r @ (X - C); J += [(r[a] - q[a] / q[2] * r[2]) / q[2] for a in (0, 1)]; z += list(u - q[:2] / q[2])
            X = X + np.linalg.lstsq(np.array(J), np.array(z), rcond=None)[0]
        v = 0
        for i, r, C, u, e in o:
            q = r @ (X - C); v += int(np.abs((u - q[:2] / q[2]) * f).max() > e); R0, C0 = sc.pose(i)[:2]; dep.append(q[2] / (R0 @ (sc.point(k) - C0))[2])
        tot += len(o); out += v; tracks += 1
        if v:                                                # the least-squares point fails: does any point fit?
            G = [s * (r[a] - u[a] * r[2]) - e / f[a] * r[2] for _, r, C, u, e in o for a in (0, 1) for s in (1, -1)]
            h = [g @ C for g, C in zip(G, [C for _, r, C, u, e in o for _ in range(4)])]
            bad += linprog(np.zeros(3), A_ub=np.array(G), b_ub=np.array(h), bounds=[(None, None)] * 3, method="highs").status == 2
    OUT[n] = dict(detections=tot, outside_at_least_squares_point=out, tracks=tracks, tracks_no_point_fits=int(bad), depth_ratio=[float(min(dep)), float(max(dep))]); print(n, OUT[n])
json.dump(OUT, open("results/lp_assumptions.json", "w"), indent=1)
