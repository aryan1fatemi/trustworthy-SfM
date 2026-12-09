"""Export the COLMAP model, ground truth and the uncertainty sets to viewer_data.js for viewer.html.
Run in this folder:  python export_viewer_data.py
Everything is in the gauge frame used by the LPs: camera 22 = origin with its axes, x of camera 20's centre = -1.
  sparse points   every COLMAP 3D point (colour from COLMAP)
  cameras         COLMAP pose and GT pose (GT only for evaluation)
  sets            'fixed'   rotations fixed at COLMAP's      (points500/points500_fixedR.json)
                  'mc1', 'mc2'  joint McCormick LP, +-1 / +-2 deg, depth +-50% (mccormick_joint/); centre boxes only
                  'cpa', 'cps'  same LP, rotation bounds from cp_rotation.py (one angle / BA sigma), points seen in >= 3 views
                  per camera: centre box; per sampled point (500): box and GT point
                  convex polytopes {C : d.C <= h} where they were computed (42 directions):
                    fixed: 21, 13, 2, 7, 28 (colmapR_fixed_joint_center)
"""
import os, sys, json
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection, ConvexHull

sys.path.insert(0, r"C:\Users\fatem\COLMAP\nerf_synthetic\joint_sets")
from geom import Scene, registration_order
from colmap_io import read_model

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.dirname(HERE)
SCENE = r"C:\Users\fatem\COLMAP\nerf_synthetic\chair\chair_spiral30"
MODEL = os.path.join(SCENE, "COLMAP results exhaustive")
S = 1.169788407255108                          # scene units per gauge unit (GT distance of the gauge)


def rnd(a, n=5):
    return [round(float(x), n) for x in np.ravel(a)]


def polytope(D, h):
    """vertices and triangles of {x : D x <= h} (bounded)."""
    D, h = np.asarray(D, float), np.asarray(h, float)
    # Chebyshev centre: an interior point
    nrm = np.linalg.norm(D, axis=1)
    r = linprog(np.r_[0, 0, 0, -1], A_ub=np.c_[D, nrm], b_ub=h, bounds=[(None, None)] * 3 + [(0, None)], method="highs")
    if r.status != 0 or r.x[3] <= 1e-9:
        return None
    hs = HalfspaceIntersection(np.c_[D, -h], r.x[:3])
    V = hs.intersections
    hull = ConvexHull(V)
    return dict(v=[rnd(p) for p in V], f=[[int(a) for a in t] for t in hull.simplices])


_, imgs, _ = read_model(MODEL)
cams = registration_order(SCENE, imgs, 30, MODEL)
sc = Scene(SCENE, MODEL, cams)
gt = sc.load_gt()
gp, _ = sc.gt_in_gauge(gt, cams, [])

cameras = []
for i in cams:
    fx, fy, cx, cy = sc.intr[i][:4]
    R, C = sc.pose(i)
    cam = sc.cams[sc.imgs[i].camera_id]
    cameras.append(dict(name=sc.imgs[i].name, f=[float(fx), float(fy)], c=[float(cx), float(cy)], wh=[cam.w, cam.h],
                        colmap=dict(R=rnd(R, 6), C=rnd(C)), gt=dict(R=rnd(gp[i][0], 6), C=rnd(gp[i][1])),
                        gauge="origin" if i == sc.i1 else ("scale" if i == sc.i2 else None)))

pts = np.array([sc.point(k) for k in sc.pts])
rgb = np.array([sc.pts[k].rgb for k in sc.pts])
keep = np.all(np.abs(pts - np.median(pts, axis=0)) < 20 * np.percentile(np.abs(pts - np.median(pts, axis=0)), 90, axis=0), axis=1)
track = np.array([len(set(sc.pts[k].image_ids.tolist())) for k in sc.pts])     # views per point (track length)
sparse = dict(xyz=rnd(pts[keep], 4), rgb=[int(x) for x in rgb[keep].ravel()], track=[int(t) for t in track[keep]])

GTP = json.load(open(os.path.join(RES, "points500", "points_gt.json")))
sets = {}
for key, fn, label in (("fixed", "points500_fixedR.json", "rotations fixed at COLMAP's"),):
    J = json.load(open(os.path.join(RES, "points500", fn)))
    cen = {n: dict(lo=rnd(v["lo"]), hi=rnd(v["hi"]), gt_inside=bool(v.get("gt_inside")))
           for n, v in J["centre_ranges"].items()}
    pr = {}
    for k, v in J["point_ranges"].items():
        g = GTP.get(k, {}).get("depth")
        inside = bool(g is not None and np.all(np.array(g) >= np.array(v["lo"]) - 1e-9) and np.all(np.array(g) <= np.array(v["hi"]) + 1e-9))
        pr[k] = dict(lo=rnd(v["lo"]), hi=rnd(v["hi"]), colmap=rnd(v["colmap"]), gt=rnd(g) if g is not None else None,
                     gt_inside=inside, views=v.get("views"))
    sets[key] = dict(label=label, eps=J["eps_px"], scheme=J["scheme"], centres=cen, points=pr, polytopes={})

for key, fn, lab in (("mc1", "rot1_depth50", "±1°"), ("mc2", "rot2_depth50", "±2°"),
                     ("cpa", "cp_plain_views3", "±0.557°, CP from Lego"), ("cps", "cp_sigma_views3", "7.6 BA sigma, CP from Lego")):
    J = json.load(open(os.path.join(RES, "mccormick_joint", fn + ".json")))
    sets[key] = dict(label="rotations unknown (%s), McCormick" % lab, eps=3.0, scheme="mult", points={}, polytopes={},
                     centres={n: dict(lo=rnd(v["lo"]), hi=rnd(v["hi"]), gt_inside=v["gt_inside"]) for n, v in J["cameras"].items()})

for fn in ("joint_center.json", "joint_center_7_28.json"):
    J = json.load(open(os.path.join(RES, "colmapR_fixed_joint_center", fn)))
    for n, v in J.items():
        p = polytope(v["dirs"], np.asarray(v["h"]) / S)      # joint_center files are in scene units (x S)
        if p:
            sets["fixed"]["polytopes"][n] = p

data = dict(scene="chair_spiral30 (30 views, exhaustive matching)", units="gauge units (1 = %.3f scene units)" % S,
            gauge=dict(origin=sc.imgs[sc.i1].name, scale=sc.imgs[sc.i2].name), cameras=cameras, sparse=sparse, sets=sets)
with open(os.path.join(HERE, "viewer_data.js"), "w") as f:
    f.write("window.VIEWER_DATA = ")
    json.dump(data, f, separators=(",", ":"))
    f.write(";\n")
# single self-contained page: viewer.html with the data inlined (open it directly in a browser)
html = open(os.path.join(HERE, "viewer.html"), encoding="utf8").read()
tag = '<script src="viewer_data.js"></script>'
assert tag in html
js = "window.VIEWER_DATA = " + json.dumps(data, separators=(",", ":")) + ";"
open(os.path.join(HERE, "set_viewer.html"), "w", encoding="utf8").write(html.replace(tag, "<script>" + js + "</script>"))
print("-> set_viewer.html (standalone)")
print("%d cameras, %d sparse points (%d dropped as far outliers), sets: %s"
      % (len(cameras), int(keep.sum()), int((~keep).sum()),
         {k: (len(v["centres"]), len(v["points"]), sorted(v["polytopes"])) for k, v in sets.items()}))
print("-> viewer_data.js (%.1f MB)" % (os.path.getsize(os.path.join(HERE, "viewer_data.js")) / 1e6))
