import sys, os, numpy as np
sys.path.insert(0, r"C:\Users\fatem\COLMAP\nerf_synthetic\joint_sets")
from geom import Scene, registration_order
from colmap_io import read_model
SCENE = r"C:\Users\fatem\COLMAP\nerf_synthetic\chair\chair_spiral30"; MODEL = os.path.join(SCENE, "COLMAP results exhaustive")
_, imgs, _ = read_model(MODEL); cams = registration_order(SCENE, imgs, 30, MODEL); sc = Scene(SCENE, MODEL, cams)
gp, _ = sc.gt_in_gauge(sc.load_gt(), cams, [])
cnt = {}
for i in cams:
    for k in sc.det[i]: cnt[k] = cnt.get(k, 0) + 1
L = [k for k, c in cnt.items() if c >= 2]
rows = []   # (cam, k, r_colmap (linf px, from eps_list trick), true err linf px)
for k in L:
    obs = [(i, gp[i][0], gp[i][1], x) for i in cams if k in sc.det[i] for x in sc.det[i][k]]
    A, b = [], []
    for _, R, C, x in obs:
        for r in (R[0] - x[0] * R[2], R[1] - x[1] * R[2]): A.append(r); b.append(r @ C)
    X = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    for _ in range(8):
        J, res = [], []
        for _, R, C, x in obs:
            q = R @ (X - C); res += [q[0]/q[2]-x[0], q[1]/q[2]-x[1]]
            J += [(R[0]-q[0]/q[2]*R[2])/q[2], (R[1]-q[1]/q[2]*R[2])/q[2]]
        X = X - np.linalg.lstsq(np.array(J), np.array(res), rcond=None)[0]
    rr = {}
    for i in set(o[0] for o in obs):
        rr[i] = sc.eps_list(i, k, 1e-12, "mult", kappa=1.0, cap=1e15)        # = COLMAP linf residual r
    seen = {}
    for i, R, C, x in obs:
        q = R @ (X - C); f = sc.f[i][0]
        t = max(abs(q[0]/q[2]-x[0]), abs(q[1]/q[2]-x[1])) * f
        j = seen.get(i, 0); seen[i] = j + 1
        rows.append((i, k, rr[i][j], t, cnt[k]))
cam = np.array([r[0] for r in rows]); r = np.array([r[2] for r in rows]); t = np.array([r[3] for r in rows]); v = np.array([r[4] for r in rows])
print("detections", len(r), " COLMAP residual r: median %.2f 95%% %.2f max %.2f | true err: median %.2f 95%% %.2f 99%% %.2f max %.2f" % (np.median(r), np.percentile(r,95), r.max(), np.median(t), np.percentile(t,95), np.percentile(t,99), t.max()))
sig = {}
for i in cams:
    m = cam == i; sig[i] = 1.4826 * np.median(r[m])        # robust scale of the linf residual per image
s = np.array([sig[i] for i in cam])
print("per-image robust scale sigma_i: median %.2f range %.2f-%.2f px" % (np.median(list(sig.values())), min(sig.values()), max(sig.values())))
def rep(name, e):
    miss = t > e
    per_img = np.array([miss[cam == i].sum() for i in cams])
    print("%-34s window median %.2f mean %.2f | misses %4d (%.2f%%), 2-view misses %d, images with misses %d/30, max per image %d"
          % (name, np.median(e), e.mean(), miss.sum(), 100*miss.mean(), miss[v == 2].sum(), (per_img > 0).sum(), per_img.max()))
rep("max(3, 1.5 r)   [current]", np.maximum(3, 1.5*r))
rep("max(2, 1.5 r)", np.maximum(2, 1.5*r))
rep("max(1, 1.5 r)", np.maximum(1, 1.5*r))
rep("max(1, 2 r)", np.maximum(1, 2*r))
rep("max(1, r + 1)", np.maximum(1, r + 1))
for k_ in (3, 4, 5):
    rep("max(%d sigma_i, 1.5 r)" % k_, np.maximum(k_*s, 1.5*r))
    rep("max(%d sigma_i, 2 r)" % k_, np.maximum(k_*s, 2*r))
print("corr(r, true err) %.2f; true err / r median %.2f; detections with r < 0.5 but true err > 1: %d" % (np.corrcoef(r, t)[0,1], np.median(t / np.maximum(r, 1e-6)), ((r < 0.5) & (t > 1)).sum()))
for k_ in (6, 8):
    rep("max(%d sigma_i, 1.5 r)" % k_, np.maximum(k_*s, 1.5*r))
rep("max(1, 1.5 r, 4 sigma_i)", np.maximum.reduce([np.ones_like(r), 1.5*r, 4*s]))
rep("max(1.5, 2 r)", np.maximum(1.5, 2*r))
rep("max(2, 2 r)", np.maximum(2, 2*r))
lev = 2*v/(2*v-3.0)                 # 1 / (1 - mean leverage), mean leverage = 3 / (2 n) for a point seen n times
print("--- leverage-corrected residual r / (1 - 3/(2n)):  factor 4 at n=2, 2 at n=3, 1.18 at n=10")
rep("max(3 sigma_i, r/(1-h))", np.maximum(3*s, r*lev))
rep("max(4 sigma_i, r/(1-h))", np.maximum(4*s, r*lev))
rep("max(4 sigma_i, 1.5 r/(1-h))", np.maximum(4*s, 1.5*r*lev))
rep("max(1, 1.5 r/(1-h))", np.maximum(1, 1.5*r*lev))
for n in (2, 3, 4, 6, 10):
    m = v == n
    print("  n=%2d: detections %5d, misses current %d, max(4s, r/(1-h)) %d, window median %.2f" % (n, m.sum(), (t[m] > np.maximum(3, 1.5*r[m])).sum(), (t[m] > np.maximum(4*s[m], r[m]*lev[m])).sum(), np.median(np.maximum(4*s[m], r[m]*lev[m]))))
