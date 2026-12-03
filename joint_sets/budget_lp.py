"""Box set vs per-image budget vs per-image grouped budget: camera-centre ranges (LP, HiGHS).

    python budget_lp.py --scene /path/chair_spiral30 --model "/path/chair_spiral30/COLMAP results exhaustive" \
        --inputs budget_inputs --procs 32 --out results_budget [box single grouped]

Common setup: user window eps (default 3 px) for every detection; TRUE rotations (ablation of the uncertainty set);
detections flagged 'far' in <inputs>/gt30_mesh.json removed (the one ground-truth-dependent step).
  box       |d_ik,u|, |d_ik,v| <= eps
  single    box + per image  sum_k tau_ik <= Gamma_i, constant mean / second moment (model M0 in cond30_mu.json)
  grouped   box + per image and group  sum_{k in g} tau_ik <= Gamma_ig; g = well- / poorly-localised detections,
            median split per image of the cross-fitted conditional mean mu(x) (model M3: SIFT scale, Foerstner
            precision, viewing-angle deviation)
tau_ik = (|d_u| + |d_v|) / eps in [0, 2]. In the LP: w = z d is linear and z <= zbar (depth upper bounds from small
decoupled LPs over the box ranges in <inputs>/socp30_fixed.json), so |w_c| / (zbar eps) <= a_c and sum a <= Gamma
is implied by the true budget. Gamma = sum mu + 2L/3 + sqrt(4 L^2 / 9 + 2 L sum nu) (Bernstein), L = ln(1 / a),
a = alpha / number of budget events."""
import os, json, time, argparse, numpy as np
from multiprocessing import Pool
from scipy import sparse
from scipy.optimize import linprog
from geom import Scene, registration_order, box_normals
from colmap_io import read_model

ZMIN = 1e-3


def margin(V, a):
    L = np.log(1 / a)
    return 2 * L / 3 + np.sqrt(4 * L ** 2 / 9 + 2 * L * V)


def _zb(task):
    """max depth of one point in each of its cameras: its own windows, viewing centres anywhere in their boxes."""
    rows, cbox, R2, slots = task
    nvar = 3 + 3 * len(cbox)
    A, b = [], []
    for g, slot, rhs in rows:
        a = np.zeros(nvar); a[:3] = g
        if slot is not None:
            a[3 + 3 * slot:6 + 3 * slot] = -g
        A.append(a); b.append(rhs)
    bnds = [(None, None)] * 3 + [bd for lo, hi in cbox for bd in zip(lo, hi)]
    out = []
    for r2, slot in zip(R2, slots):
        c = np.zeros(nvar); c[:3] = -r2
        if slot is not None:
            c[3 + 3 * slot:6 + 3 * slot] = r2
        res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=bnds, method="highs")
        out.append(-res.fun if res.status == 0 else np.inf)
    return out


def depth_bounds(sc, cams, det, gp, boxes, procs):
    name = {i: sc.imgs[i].name for i in cams}
    by_pt = {}
    for (i, k) in det:
        by_pt.setdefault(k, []).append(i)
    tasks, keys = [], []
    for k, cs in by_pt.items():
        others = [c for c in cs if c != sc.i1]
        slot = {i: n for n, i in enumerate(others)}
        slot[sc.i1] = None
        cbox = [(boxes[name[i]]["lo"], boxes[name[i]]["hi"]) for i in others]
        rows = []
        for i in cs:
            for xn, e, _ in det[(i, k)]:
                for n in box_normals(xn, sc.f[i], e):
                    rows.append((n @ gp[i][0], slot[i], 0.0))
                rows.append((-gp[i][0][2], slot[i], -ZMIN))
        tasks.append((rows, cbox, [gp[i][0][2] for i in cs], [slot[i] for i in cs]))
        keys.append([(i, k) for i in cs])
    with Pool(procs) as p:
        res = p.map(_zb, tasks, chunksize=50)
    return {ik: v for ks, vs in zip(keys, res) for ik, v in zip(ks, vs)}


def build(a, mode):
    _, imgs, _ = read_model(a.model)
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    gp, _ = sc.gt_in_gauge(sc.load_gt(), cams, [])
    G = json.load(open(os.path.join(a.inputs, "gt30_mesh.json")))
    det = {}                                            # (i, k) -> [(xn, eps, key)]
    for i in cams:
        im = sc.imgs[i]
        js = {}
        for j in np.flatnonzero(im.p3d_ids >= 0):
            js.setdefault(int(im.p3d_ids[j]), []).append(int(j))
        for k, xs in sc.det[i].items():
            keep = [(np.asarray(x, float), a.eps, "%s:%d" % (im.name, j)) for x, j in zip(xs, js[k])
                    if (G.get(im.name, {}).get(str(j)) or [0, 0, "ok"])[2] != "far"]
            if keep:
                det[(i, k)] = keep
    cnt = {}
    for i, k in det:
        cnt[k] = cnt.get(k, 0) + 1
    det = {ik: v for ik, v in det.items() if cnt[ik[1]] >= 2}
    pts = sorted({k for _, k in det})
    ci = {i: n for n, i in enumerate(cams[1:])}
    pi = {k: n for n, k in enumerate(pts)}
    nC, nX = 3 * len(ci), 3 * len(pts)
    budget = mode != "box"
    D = sum(len(v) for v in det.values())
    nv = nC + nX + (2 * D if budget else 0)
    f = {i: sc.f[i][0] for i in cams}
    zbar = {}
    if budget:
        t = time.time()
        boxes = json.load(open(os.path.join(a.inputs, "socp30_fixed.json")))["box"]
        zbar = depth_bounds(sc, cams, det, gp, boxes, a.procs)
        fin = [v for v in zbar.values() if np.isfinite(v)]
        print("  depth upper bounds: %d pairs, %d unbounded, median %.2f (%.0fs)"
              % (len(zbar), len(zbar) - len(fin), np.median(fin), time.time() - t), flush=True)
    r, c, v, b = [], [], [], []

    def row(entries, rhs):
        n = len(b)
        for cc, vv in entries:
            r.append(n); c.append(cc); v.append(vv)
        b.append(rhs)

    def lin(i, k, g, scale=1.0):
        e = [(nC + 3 * pi[k] + q, scale * g[q]) for q in range(3)]
        if i != sc.i1:
            e += [(3 * ci[i] + q, -scale * g[q]) for q in range(3)]
        return e
    aux, n_aux = {}, nC + nX
    for (i, k), lst in det.items():
        Ri = gp[i][0]
        for xn, e, key in lst:
            for n in box_normals(xn, sc.f[i], e):
                row(lin(i, k, n @ Ri), 0.0)
            row(lin(i, k, -Ri[2]), -ZMIN)
            if budget and np.isfinite(zbar[(i, k)]):      # unbounded depth: left out of the sum (still valid)
                zb = zbar[(i, k)]
                cols = []
                for gvec in (f[i] * (xn[0] * Ri[2] - Ri[0]), f[i] * (xn[1] * Ri[2] - Ri[1])):
                    for sg in (1.0, -1.0):
                        row(lin(i, k, gvec, sg / (zb * e)) + [(n_aux, -1.0)], 0.0)
                    cols.append(n_aux); n_aux += 1
                aux.setdefault(i, []).append((key, cols))
    Gam = {}
    if budget:
        MU = json.load(open(os.path.join(a.inputs, "cond30_mu.json")))
        model = "M0" if mode == "single" else "M3"
        nev = len(cams) * (1 if mode == "single" else 2)
        for i, lst in aux.items():
            mu = np.array([MU[model][key][0] for key, _ in lst]); nu = np.array([MU[model][key][1] for key, _ in lst])
            groups = {"all": np.ones(len(lst), bool)} if mode == "single" else {"well": mu <= np.median(mu), "poor": mu > np.median(mu)}
            for gname, m in groups.items():
                g = mu[m].sum() + margin(nu[m].sum(), a.alpha / nev)
                Gam["%s/%s" % (sc.imgs[i].name, gname)] = dict(Gamma=float(g), n=int(m.sum()), mean_mu=float(mu[m].mean()))
                row([(cc, 1.0) for (key, cols), mm in zip(lst, m) if mm for cc in cols], g)
    A = sparse.csr_matrix((v, (r, c)), shape=(len(b), nv))
    bounds = [(None, None)] * (nC + nX) + [(0, None)] * (nv - nC - nX)
    x2 = gp[sc.i2][1][0]
    bounds[3 * ci[sc.i2]] = (x2, x2)
    info = dict(cams=cams, names={i: sc.imgs[i].name for i in cams}, ci=ci, i2=sc.i2, gt={i: gp[i][1] for i in cams},
                Gam=Gam, D=D)
    return A, np.array(b), bounds, nv, info


_W = {}


def _init(A, b, bounds, nv, limit=3600.0):
    _W.update(A=A, b=b, bounds=bounds, nv=nv, limit=limit)


def _solve(task):
    col, sg = task
    cvec = np.zeros(_W["nv"]); cvec[col] = sg
    t = time.time()
    res = linprog(cvec, A_ub=_W["A"], b_ub=_W["b"], bounds=_W["bounds"], method="highs-ipm",
                  options={"time_limit": _W["limit"]})
    return col, sg, (sg * res.fun if res.status == 0 else None), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", nargs="*", default=["box", "single", "grouped"])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", default="budget_inputs", help="folder with gt30_mesh.json, cond30_mu.json, socp30_fixed.json")
    ap.add_argument("--n-cams", type=int, default=30)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--lp-time-limit", type=float, default=3600, help="seconds per range LP; then reported unsolved")
    ap.add_argument("--out", default="results_budget")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = {}
    for mode in a.modes:
        T0 = time.time()
        A, b, bounds, nv, info = build(a, mode)
        cams, ci = info["cams"], info["ci"]
        print("%-8s %d detections, %d variables, %d rows (built %.0fs)" % (mode, info["D"], nv, A.shape[0], time.time() - T0), flush=True)
        for key, g in info["Gam"].items():
            if key.split("/")[0] in ("1.png", "22.png"):
                print("   %-12s %4d detections, mean mu %.3f, Gamma %.1f" % (key, g["n"], g["mean_mu"], g["Gamma"]), flush=True)
        tasks = [(3 * ci[i] + d, sg) for i in cams[1:] for d in range(3) if not (i == info["i2"] and d == 0) for sg in (1, -1)]
        with Pool(a.procs, initializer=_init, initargs=(A, b, bounds, nv, a.lp_time_limit)) as p:
            res, t1 = [], time.time()
            for r_ in p.imap_unordered(_solve, tasks):
                res.append(r_)
                print("    LP %3d / %d done (%s, %.0fs; elapsed %.0fs)"
                      % (len(res), len(tasks), "solved" if r_[2] is not None else "UNSOLVED", r_[3], time.time() - t1), flush=True)
        ext = {(col, sg): val for col, sg, val, _ in res}
        R = {}
        for i in cams[1:]:
            lo, hi = np.zeros(3), np.zeros(3)
            for d in range(3):
                col = 3 * ci[i] + d
                if i == info["i2"] and d == 0:
                    lo[d] = hi[d] = info["gt"][i][0]
                    continue
                lo[d] = ext[(col, 1)] if ext[(col, 1)] is not None else -np.inf     # minimum
                hi[d] = ext[(col, -1)] if ext[(col, -1)] is not None else np.inf    # maximum
            g = info["gt"][i]
            R[info["names"][i]] = dict(lo=lo.tolist(), hi=hi.tolist(), inside=bool(np.all((g >= lo - 1e-6) & (g <= hi + 1e-6))))
        out[mode] = dict(ranges=R, budgets=info["Gam"])
        W = np.array([np.subtract(x["hi"], x["lo"]) for x in R.values()])
        print("  %d LPs, median %.1fs, unsolved %d; GT inside %d / %d; median width x y z %s (%.0fs)"
              % (len(res), np.median([x[3] for x in res]), sum(x[2] is None for x in res),
                 sum(x["inside"] for x in R.values()), len(R), np.round(np.median(W, 0), 4), time.time() - T0), flush=True)
        if "box" in out and mode != "box":
            B = out["box"]["ranges"]
            rat = np.array([np.subtract(R[n]["hi"], R[n]["lo"]) / np.subtract(B[n]["hi"], B[n]["lo"]) for n in R
                            if np.all(np.subtract(B[n]["hi"], B[n]["lo"]) > 1e-9)])
            print("  width / box: median per axis %s, overall %.3f" % (np.round(np.median(rat, 0), 3), np.median(rat)), flush=True)
        json.dump(out, open(os.path.join(a.out, "budget_lp_eps%g_%s.json" % (a.eps, "_".join(a.modes))), "w"), indent=1)


if __name__ == "__main__":
    main()
