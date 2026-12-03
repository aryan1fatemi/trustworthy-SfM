"""Box set vs per-image budget with COLMAP rotations and rotation bounds: camera-centre and rotation ranges (LP, HiGHS).

    python budget_rot_lp.py box single --scene /path/chair_spiral30 --model "/path/chair_spiral30/COLMAP results exhaustive" \
        --rot /path/chair_spiral30_COLMAP_results_exhaustive_rotation_bounds.json --inputs budget_inputs --procs 32 --out results

Setup: window eps (default 3 px) for every detection; rotations R_i = R_hat_i Exp(delta_i), delta_i in the per-camera
bounds of rotation_bounds.py, linearised in delta with a slack covering the linearisation error (known_rotation.py);
detections flagged 'far' in <inputs>/gt30_mesh.json removed (the one ground-truth-dependent step).
  box       |d_ik,u|, |d_ik,v| <= eps                                     (known_rotation.build, scheme fixed)
  single    box + per image  sum_k (|d_ik,u| + |d_ik,v|) / eps <= Delta_i,  Delta_i from model M0 in cond30_mu.json
  grouped   box + per image and group (well- / poorly-localised, median split of model M3) budget
Budget rows. With v = R (X - C) and z = v_3 the depth, w_c = z d_c = g_c (X - C), g_c = f_c (x_c R[2] - R[c]) (pixels).
At R = R_hat Exp(delta), g_c (X - C) = lin_c + r_c with lin_c = g_hat_c (X - C) + (d_hat x g_hat_c) . delta and
|r_c| <= |g_c| rot_slack(theta_i, D_ik, |d_hat|) (same bound as the window rows). The depth upper bound is
zbar = r_hat_3 . d_hat + theta_i |d_hat| + D_ik (|(X - C) - d_hat| <= D_ik is the rotation model's assumption). Rows
    +- lin_c / (zbar eps) - a_c <= |g_c| slack / (zbar eps),   a_c >= 0,   sum_{k, c} a_c <= Delta_i
are implied by the true budget, so the set contains the truth whenever the box event, the rotation bounds and the
budget events hold. The right-hand sides are window widths given away by the linearisation; their sum per image is
printed next to Delta_i.
Delta_i = sum mu + 2L/3 + sqrt(4 L^2 / 9 + 2 L sum nu) (Bernstein, as in budget_lp.py), L = ln(1 / a), a = alpha / events.
Every solved range LP is appended to a checkpoint (<out>/budget_rot_<mode>.ranges.jsonl); a rerun skips them."""
import os, json, time, argparse, numpy as np
from multiprocessing import Pool
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from geom import Scene, registration_order
from colmap_io import read_model
from known_rotation import build as build_box, rot_slack
from budget_lp import margin

ZMIN = 1e-3


def load_rot(path, sc, cams, D_default):
    """rotation model (box, theta, D(i, k)) from rotation_bounds.py, as in known_rotation.py."""
    J = json.load(open(path))
    by = {sc.imgs[i].name: i for i in cams}
    box, theta = {}, {}
    for nm, r in J["cameras"].items():
        if nm in by:
            box[by[nm]], theta[by[nm]] = (r["lo"], r["hi"]), r["theta"]
    missing = [sc.imgs[i].name for i in cams[1:] if i not in box]
    if missing:
        raise SystemExit("--rot file has no bounds for %d cameras, e.g. %s" % (len(missing), missing[:3]))
    Dc = {by[nm]: v for nm, v in J.get("D_cam", {}).items() if nm in by}
    Dt = {int(k): v for k, v in J.get("D_track", {}).items()}
    fin = lambda v: v if v is not None and np.isfinite(v) else D_default
    return box, theta, (lambda i, k: fin(Dc.get(i, 0.0)) + fin(Dt.get(k)))


def drop_far(sc, cams, G):
    """remove detections flagged 'far' from sc.det / sc.px; keys[(i, k)] = ['name:j', ...] of the kept ones."""
    keys, n_far = {}, 0
    for i in cams:
        im = sc.imgs[i]
        js = {}
        for j in np.flatnonzero(im.p3d_ids >= 0):
            js.setdefault(int(im.p3d_ids[j]), []).append(int(j))
        for k in list(sc.det[i]):
            keep = [m for m, j in enumerate(js[k]) if (G.get(im.name, {}).get(str(j)) or [0, 0, "ok"])[2] != "far"]
            n_far += len(js[k]) - len(keep)
            if keep:
                sc.det[i][k] = [sc.det[i][k][m] for m in keep]
                sc.px[i][k] = [sc.px[i][k][m] for m in keep]
                keys[(i, k)] = ["%s:%d" % (im.name, js[k][m]) for m in keep]
            else:
                del sc.det[i][k], sc.px[i][k]
    return keys, n_far


def build(a, mode, sc, cams, rot, keys):
    A0, b0, bounds0, L, ci, nC, _ = build_box(sc, cams, a.eps, "fixed", ZMIN, rot)
    nP, nv0 = nC + 3 * len(L), A0.shape[1]
    Ls = set(L)
    info = dict(ci=ci, nC=nC, nP=nP, L=L, Gam={}, D=sum(len(sc.det[i][k]) for i in cams for k in sc.det[i] if k in Ls))
    if mode == "box":
        return A0, b0, bounds0, info
    box, theta, Dfun = rot
    pos = {k: m for m, k in enumerate(L)}
    r_, c_, v_, b_ = [], [], [], []

    def row(entries, rhs):
        n = len(b_)
        for cc, vv in entries:
            r_.append(n); c_.append(cc); v_.append(vv)
        b_.append(rhs)
    aux, n_aux, left_out = {}, nv0, 0
    for i in cams:
        R, Ch = sc.pose(i)
        rotated = i in ci                                  # camera 1: R = R_hat (rotation gauge), C = 0
        for k, xs in sc.det[i].items():
            if k not in pos:
                continue
            dh = sc.point(k) - Ch
            D = Dfun(i, k)
            th = theta[i] if rotated else 0.0
            zb = R[2] @ dh + th * np.linalg.norm(dh) + D
            if not (np.isfinite(D) and np.isfinite(zb) and zb > ZMIN):
                left_out += len(xs)                        # left out of the sum: still valid (looser)
                continue
            sl = rot_slack(th, D, np.linalg.norm(dh)) if rotated else 0.0
            s = 1.0 / (zb * a.eps)
            for xn, key in zip(xs, keys[(i, k)]):
                cols, free = [], 0.0
                for c in (0, 1):
                    g = sc.f[i][c] * (xn[c] * R[2] - R[c])
                    ent = [(nC + 3 * pos[k] + q, g[q]) for q in range(3)]
                    if rotated:
                        ent += [(3 * ci[i] + q, -g[q]) for q in range(3)]
                        ent += [(nP + 3 * ci[i] + q, gd) for q, gd in enumerate(np.cross(dh, g))]
                    rhs = np.linalg.norm(g) * sl * s
                    for sg in (1.0, -1.0):
                        row([(cc, sg * vv * s) for cc, vv in ent] + [(n_aux, -1.0)], rhs)
                    cols.append(n_aux); n_aux += 1; free += rhs
                aux.setdefault(i, []).append((key, cols, free))
    MU = json.load(open(os.path.join(a.inputs, "cond30_mu.json")))
    model = "M0" if mode == "single" else "M3"
    nev = len(cams) * (1 if mode == "single" else 2)
    for i, lst in aux.items():
        mu = np.array([MU[model][key][0] for key, _, _ in lst]); nu = np.array([MU[model][key][1] for key, _, _ in lst])
        fr = np.array([f_ for _, _, f_ in lst])
        groups = {"all": np.ones(len(lst), bool)} if mode == "single" else {"well": mu <= np.median(mu), "poor": mu > np.median(mu)}
        for gname, m in groups.items():
            g = mu[m].sum() + margin(nu[m].sum(), a.alpha / nev)
            info["Gam"]["%s/%s" % (sc.imgs[i].name, gname)] = dict(Delta=float(g), n=int(m.sum()), mean_mu=float(mu[m].mean()),
                                                                 linearisation_slack=float(fr[m].sum()))
            row([(cc, 1.0) for (key, cols, _), mm in zip(lst, m) if mm for cc in cols], g)
    if left_out:
        print("  %d detections left out of the budget sums (no depth bound)" % left_out, flush=True)
    B = sparse.csr_matrix((v_, (r_, c_)), shape=(len(b_), n_aux))
    A = sparse.vstack([sparse.hstack([A0, sparse.csr_matrix((A0.shape[0], n_aux - nv0))]), B]).tocsr()
    bounds = list(bounds0) + [(0, None)] * (n_aux - nv0)
    return A, np.concatenate([b0, b_]), bounds, info


_W = {}


def _init(A, b, bounds, limit):
    _W.update(A=A, b=b, bounds=bounds, limit=limit)


def _solve(task):
    col, sg = task
    cvec = np.zeros(_W["A"].shape[1]); cvec[col] = sg
    t = time.time()
    res = linprog(cvec, A_ub=_W["A"], b_ub=_W["b"], bounds=_W["bounds"], method="highs-ipm",
                  options={"time_limit": _W["limit"]})
    return col, sg, (sg * res.fun if res.status == 0 else None), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", nargs="*", default=["box", "single"])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rot", required=True, help="rotation bounds json from rotation_bounds.py")
    ap.add_argument("--rot-D", type=float, default=0.5, help="D where the rotation file has none (as known_rotation.py)")
    ap.add_argument("--no-rot-ranges", action="store_true", help="skip the min / max of every rotation component")
    ap.add_argument("--inputs", default="budget_inputs", help="folder with gt30_mesh.json, cond30_mu.json")
    ap.add_argument("--n-cams", type=int, default=30)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--lp-time-limit", type=float, default=3600, help="seconds per range LP; then reported unsolved")
    ap.add_argument("--build-only", action="store_true", help="build the LPs, print sizes and budgets, solve nothing")
    ap.add_argument("--out", default="results_budget_rot")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    _, imgs, _ = read_model(a.model)
    cams = registration_order(a.scene, imgs, a.n_cams, a.model)
    sc = Scene(a.scene, a.model, cams)
    keys, n_far = drop_far(sc, cams, json.load(open(os.path.join(a.inputs, "gt30_mesh.json"))))
    rot = load_rot(a.rot, sc, cams, a.rot_D)
    print("%d 'far' detections removed; rotation bounds |delta| median %.2f deg, max %.2f deg"
          % (n_far, np.degrees(np.median(list(rot[1].values()))), np.degrees(max(rot[1].values()))), flush=True)
    gt = sc.load_gt()
    gp = sc.gt_in_gauge(gt, cams, [])[0] if gt is not None and all(sc.imgs[i].name in gt for i in cams) else {}
    path = os.path.join(a.out, "budget_rot_eps%g_%s.json" % (a.eps, "_".join(a.modes)))
    out = json.load(open(path)) if os.path.exists(path) else {}
    for mode in a.modes:
        T0 = time.time()
        A, b, bounds, info = build(a, mode, sc, cams, rot, keys)
        ci, nC, nP = info["ci"], info["nC"], info["nP"]
        print("%-8s %d detections, %d variables, %d rows, %d nonzeros (built %.0fs)"
              % (mode, info["D"], A.shape[1], A.shape[0], A.nnz, time.time() - T0), flush=True)
        if info["Gam"]:
            rat = [g["linearisation_slack"] / g["Delta"] for g in info["Gam"].values()]
            print("  linearisation slack (window widths given away) / Delta per image: median %.2f, range %.2f-%.2f"
                  % (np.median(rat), min(rat), max(rat)), flush=True)
            for key, g in info["Gam"].items():
                if key.split("/")[0] in ("1.png", "22.png"):
                    print("   %-12s %4d detections, mean mu %.3f, Delta %.1f, slack %.1f"
                          % (key, g["n"], g["mean_mu"], g["Delta"], g["linearisation_slack"]), flush=True)
        if a.build_only:
            continue
        fixed = lambda j: bounds[j][0] is not None and bounds[j][0] == bounds[j][1]
        cols = [3 * ci[i] + d for i in cams[1:] for d in range(3) if not fixed(3 * ci[i] + d)]
        if not a.no_rot_ranges:
            cols += [nP + 3 * ci[i] + d for i in cams[1:] for d in range(3)]
        tasks = [(j, sg) for j in cols for sg in (1, -1)]
        ckpt = os.path.join(a.out, "budget_rot_eps%g_%s.ranges.jsonl" % (a.eps, mode))
        ext = {}
        if os.path.exists(ckpt):
            for line in open(ckpt):
                try:
                    j, sg, v, dt = json.loads(line)
                except ValueError:
                    continue
                if v is not None:
                    ext[(j, sg)] = v
        todo = [t for t in tasks if t not in ext]
        print("  %d range LPs (%d already in %s)" % (len(tasks), len(tasks) - len(todo), os.path.basename(ckpt)), flush=True)
        times, n_un = [], 0
        with open(ckpt, "a") as fck, Pool(a.procs, initializer=_init, initargs=(A, b, bounds, a.lp_time_limit)) as p:
            t1 = time.time()
            for n, (j, sg, v, dt) in enumerate(p.imap_unordered(_solve, todo), 1):
                fck.write(json.dumps([j, sg, v, dt]) + "\n"); fck.flush()
                times.append(dt); n_un += v is None
                if v is not None:
                    ext[(j, sg)] = v
                print("    LP %3d / %d %s (%.0fs; elapsed %.0fs)" % (n, len(todo), "solved" if v is not None else "UNSOLVED",
                                                                    dt, time.time() - t1), flush=True)

        def rng(j):
            if fixed(j):
                return bounds[j]
            return ext.get((j, 1), -np.inf), ext.get((j, -1), np.inf)
        C, Rr = {}, {}
        for i in cams[1:]:
            nm = sc.imgs[i].name
            lo, hi = map(np.array, zip(*[rng(3 * ci[i] + d) for d in range(3)]))
            C[nm] = dict(lo=lo.tolist(), hi=hi.tolist(), colmap=sc.pose(i)[1].tolist())
            if i in gp:
                g = gp[i][1]
                C[nm].update(gt=g.tolist(), inside=bool(np.all((g >= lo - 1e-6) & (g <= hi + 1e-6))))
            if not a.no_rot_ranges:
                lo, hi = map(np.array, zip(*[rng(nP + 3 * ci[i] + d) for d in range(3)]))
                Rr[nm] = dict(lo_deg=np.degrees(lo).tolist(), hi_deg=np.degrees(hi).tolist(),
                              bound_lo_deg=np.degrees(rot[0][i][0]).tolist(), bound_hi_deg=np.degrees(rot[0][i][1]).tolist())
                if i in gp:
                    dg = Rotation.from_matrix(sc.pose(i)[0].T @ gp[i][0]).as_rotvec()
                    Rr[nm].update(gt_deg=np.degrees(dg).tolist(), inside=bool(np.all((dg >= lo - 1e-9) & (dg <= hi + 1e-9))))
        out[mode] = dict(centre_ranges=C, rotation_ranges=Rr, budgets=info["Gam"])
        W = np.array([np.subtract(x["hi"], x["lo"]) for x in C.values()])
        print("  centres: GT inside %d / %d; median width x y z %s; unsolved %d; median LP %.0fs (%.0fs)"
              % (sum(x.get("inside", False) for x in C.values()), len(C), np.round(np.median(W, 0), 4), n_un,
                 np.median(times) if times else 0, time.time() - T0), flush=True)
        if Rr:
            Wr = np.array([np.subtract(x["hi_deg"], x["lo_deg"]) for x in Rr.values()])
            print("  rotations: GT inside %d / %d; median width (deg) %s" % (sum(x.get("inside", False) for x in Rr.values()),
                                                                           len(Rr), np.round(np.median(Wr, 0), 3)), flush=True)
        if "box" in out and mode != "box":
            Bx = out["box"]["centre_ranges"]
            rat = []
            for nm in C:
                for d in range(3):
                    wb = Bx[nm]["hi"][d] - Bx[nm]["lo"][d]
                    if wb > 1e-9 and np.isfinite(wb):
                        lo = max(C[nm]["lo"][d], Bx[nm]["lo"][d]); hi = min(C[nm]["hi"][d], Bx[nm]["hi"][d])
                        rat.append((d, (hi - lo) / wb))          # unsolved ends: box bound (valid, F_Delta inside F)
            rat = np.array(rat)
            print("  width / box (box bound for unsolved ends): median per axis %s, overall %.3f"
                  % ([round(float(np.median(rat[rat[:, 0] == d, 1])), 3) for d in range(3)], np.median(rat[:, 1])), flush=True)
        json.dump(out, open(path, "w"), indent=1)
    print("-> %s" % path)


if __name__ == "__main__":
    main()
