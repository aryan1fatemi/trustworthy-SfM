# LEGO dataset log

## Status (2026-11-06)
- Done: exact ground-truth render, conversion to the chair format (lego_canon/), COLMAP run (200/200 registered).
- Not done: pose accuracy vs ground truth (script ready, not yet run), choice of next experiment, where the dataset should live.

## Decisions from Ariyan
- New poses are needed (new images), so the poses in lego_gt/ are kept.
- No test split. All 200 views in one folder, named 1..200.
- The .obj is not needed in the repo (too large). Keep it outside git or in .gitignore.
- License: he thinks it is fine. The NeRF-synthetic README lists the LEGO model (BlendSwap 11490) as CC-BY-NC: attribution required, no commercial use.

## Setup
- Blender 5.2.2 LTS, headless from the terminal; Cycles on the Apple M4 Pro GPU (Metal), about 3 s per view after the first one.
- Workspace lego_work/ (the existing lego/ and chair/ are untouched).
- Model: src/Lego_856_Bulldozer.blend from BlendSwap, plus an .obj/.mtl export. Neither is tracked in git (.blend 117 MB, .obj 148 MB, above GitHub's 100 MB limit).
- COLMAP 3.11.1 (CPU only, macOS). Ariyan's script comment says 3.9.1.

## Why a new dataset
- Existing lego/ has RGB and poses. Depth exists only for the test split, as 8-bit RGBA PNGs (values 0-162), so it cannot be exact GT.
- No float depth, no mesh, no train/val depth. Its transforms_*.json keys: camera_angle_x, frames (file_path, rotation, transform_matrix).
- Its camera_angle_x (0.6911) matches render_airplane.py.

## Model findings
- The imported .obj has 441 objects. After deleting 3 non-model objects: 438 meshes, 1,089,885 vertices, about 32 x 57.6 x 27.6 units.
- Deleted by name: LegoPlane_huge (material Sand, floor plate), Plane (Fill_Light) and Plane.001 (Light), two light panels about 100 units away. Left in, they would shrink the normalized model.
- Orientation: import with forward=-Z, up=Y gives an upright model. The airplane script's axes (Y/Z) lay it on its side.
- The brick baseplate under the bulldozer is part of the model (Brick_flat_* parts) and stays.
- The .obj export lost the colors: all 11 materials in the .mtl have Kd 0.8 0.8 0.8. Colors are restored from the .blend by material name (9 materials).
- The .blend cannot be loaded directly: 497 meshes, 56 hidden template meshes, modifiers on all (SUBSURF 492, BEVEL 107, EDGE_SPLIT 107, MIRROR 5, ARMATURE 2, CURVE 2), one armature, animation range 1-250. The depth step ray-casts raw meshes and ignores modifiers.
- Evaluated .blend vertices: 1,090,053. The .obj has about 1,090,045 (difference of 8, not explained). So geometry comes from the .obj and colors from the .blend.
- Glass/transparent parts (Red_Glass, transparent) count as solid in the depth maps.

## Render (render_lego.py, from render_airplane.py)
- 800x800, 64 samples, FOV 0.6911 rad, camera radius 4.0311, model normalized to a sphere of radius 1.30 (scale factor in transforms.json), poses on the upper hemisphere.
- Views 1-100 from seed 0, 101-200 from seed 1000 (same generator as render_chair.py).
- Depth: float32 z-depth along the optical axis, 0 = background, exact ray cast through the pixel centre.

## Validation of the render (6 sampled views, not all 200)
- Alpha mask vs depth>0: IoU 0.9990-0.9999.
- Depth on object: 3.097-5.220 (expected about 2.73-5.33).
- Max distance of back-projected points from origin: 1.2870-1.2991 (<= 1.30).
- Colored vs gray render: identical poses and depth on 4 views (compare_gray.py).
- Visual check of lego_canon images 1 and 150: colored bulldozer, upright, white background.

## Conversion to chair format (convert_lego.py -> lego_canon/)
- images/1..200.png composited on white, depth/1..200.npz, transforms.json (per-frame keys same as chair: file_path, depth_path, same_view_as, transform_matrix).
- Checked: 200 images, 200 depth files, frame 101 = "val r_0".
- Top-level metadata differs from the chair: LEGO has source_obj, colours_from, import_axes; the chair has source_blend, objects. To ask Ariyan whether any code reads those.

## COLMAP (run_colmap_lego.sh = chair/run_colmap.sh with only ROOT changed)
- Settings: PINHOLE, fx=fy=1111.111, cx=cy=400, one shared camera, intrinsics not refined, exhaustive matching, CPU.
- Camera in the result stayed PINHOLE 800 800 1111.111 1111.111 400 400.

| | Chair (Ariyan, COLMAP 3.9.1) | LEGO (mine, COLMAP 3.11.1) |
|---|---|---|
| Registered images | 200 | 200 |
| Points | 30,361 | 31,772 |
| Observations | 224,371 | 183,604 |
| Mean track length | 7.39 | 5.78 |
| Observations per image | 1,122 | 918 |
| Mean reprojection error | 0.453 px | 0.549 px |

- LEGO has about 5% more points but about 18% fewer observations, shorter tracks and about 20% higher reprojection error. Cause not determined: scene content and COLMAP version are confounded, and each number is a single run.
- Reprojection error is COLMAP's agreement with itself. It is not pose accuracy.

## Pose accuracy vs ground truth (NOT RUN YET)
- chair/align_translations.py is stale: it reads transforms_train/val.json and images named r_N.png, but the chair now has transforms.json and images named 1..200. The existing translation_comparison.csv uses the old names, so it appears to come from an older run and is not a baseline for these results.
- pose_check.py (in lego_work/) imports its alignment functions (Umeyama Sim(3) fit on camera centres) and works on the new layout. Usage: python pose_check.py lego_canon, then python pose_check.py ../chair. It compares positions only, not rotations.
- Results (2026-11-06, positions only, Sim(3)-aligned, scene units): chair mean 0.0052 / median 0.0046 / RMSE 0.0064 / max 0.0430 (120.png), 0.044% of the camera extent 11.758; LEGO mean 0.0089 / median 0.0076 / RMSE 0.0110 / max 0.0698 (176.png), 0.076%. LEGO error is about 1.7x the chair on every statistic. Cause not determined (scene content vs COLMAP 3.9.1 vs 3.11.1, one run each). Both are very accurate; rotations not compared.

## Open
1. Run pose_check.py on LEGO and chair; compare mean, median, max.
2. Which experiment next (joint_sets/ ?), and whether Bugatti is also mine.
3. Where lego_canon/ and the COLMAP text model should live (not committed; check du -sh first).
4. Whether transparent parts should give depth at the glass or through it.
5. Rotation error (needs the OpenGL to OpenCV flip), as a follow-up.

## Files
- Tracked: scripts (render_lego.py, convert_lego.py, run_colmap_lego.sh, check_output.py, compare_gray.py, pose_check.py, diag_*.py, check_obj.py), logs, NOTES.md.
- Not tracked: lego_gt/, lego_canon/, src/.
## joint_sets known_rotation on LEGO (2026-11-11)
- Dataset: lego30 = first 30 views of lego_canon (same render, seed 0). COLMAP fixedK registered only 22 of 30 and split them into two models (sparse_fixedK/0 and /1); the larger (22 cams) was used.
- Bug found: geom.registration_order uses re.match on "Registering image #...", but COLMAP 3.11.1 prefixes every log line, so it found only the initial pair (2 cameras). Patched copy in js_local/ uses re.search (and "in l2" instead of startswith). To report to Ariyan.
- Run: HiPerGator, account abe6165, 16 CPUs, 6m43s, MaxRSS 2.3 GB. Settings: --scheme mult, eps 3, highs-ipm, --point-ranges 500 --point-seed 0.
- Feasible: min violation 0; COLMAP's own solution violates by -1.93e-03, so "COLMAP inside: True" everywhere is automatic, not evidence.
- Cameras: true centre inside its box for 18 / 21 boxed cameras (3.png, 9.png, 25.png outside; camera 1 is the gauge origin, no box). Median centre box diagonal 0.2305; per-axis sizes 0.02-0.26 in baseline units.
- Points: 500 sampled, 0 unsolved; GT inside 465 / 489 (11 had no GT from the depth lookup). Median box diagonal 0.3335; median COLMAP point error 0.0655.
- Output: lego_work/out_lego30/ (not committed).
- Open: are the 3 camera misses due to the fixed rotations (README: COLMAP rotations 0.2-0.4 deg off)? Next test: rotation_bounds.py then known_rotation.py --rot.

## Rotation errors on lego30 (2026-11-11)
- rot_error.py measures the true per-camera rotation error (R_hat^T R_gt via geom.gt_in_gauge, same formula as known_rotation.py's --rot-ranges check).
- 22 cameras: median 0.217 deg, mean 0.366. 7.png = 0.0000 (gauge origin, R fixed to identity).
- The 3 cameras whose centre boxes missed GT are exactly the 3 with the largest rotation errors: 25.png 3.244, 3.png 0.722, 9.png 0.606. All other 19 are <= 0.363.
- So the camera misses line up with the fixed-rotation assumption (README: COLMAP rotations 0.2-0.4 deg off). This is correlation on 22 cameras, not proof; the --rot run is the test.
- 25.png is an outlier: 9x the median rotation error, and also COLMAP's worst camera by position error (0.160 vs 0.078 for the next worst).
- For rotation_bounds.py, --rho0 must exceed the true max (3.244 here). Ariyan's chair used --rho0 2.0 with max 0.71. Proposed 4.0; asked him to confirm.

## Detail on the 22-cam run's misses
- Cameras: each of the 3 misses is outside in exactly one axis (3.png y by 0.0147, 9.png x by 0.0174, 25.png y by 0.1096), and in each case COLMAP's own error in that axis exceeds the box half-width.
- Points: of the 24 misses, 19 are 2- or 3-view tracks. The 5 largest (ids 28, 2155, 2109, 2243, 1368; outside by 0.23-0.74) are all 2-view with GT 0.41-0.88 from COLMAP's own point, so those look like bad depth-lifted GT rather than bad boxes. 13 of the 24 miss by under 0.02.

## LEGO spiral 30 (2026-12-03): new camera positions, as chair_spiral30
- Why: lego30 (first 30 random views) registered only 22 / 30 in two models. Ariyan's poster uses chair_spiral30 (one ordered orbit).
- Render: render_lego.py --path spiral --count 30 -> lego_spiral30/ (chair format directly: images/1..30.png on white, depth/, transforms.json). look_at, spiral_poses, composite_on_white copied verbatim from chair/render_chair.py. Azimuth step 12 deg, elevation 15 -> 60 deg, radius 4.0311 (same as chair). ~3.6 s per view, log logs_spiral30.out.
- COLMAP: run_colmap_lego_spiral30.sh (= run_colmap_lego30.sh, only ROOT changed), exhaustive, fixed K. 30 / 30 registered, ONE model (sparse_fixedK/0 only). Camera stayed PINHOLE 800 800 1111.111 1111.111 400 400.

| | chair_spiral30 (Ariyan, exhaustive, 3.9.1) | lego_spiral30 (mine, exhaustive, 3.11.1) |
|---|---|---|
| Registered | 30 / 30 | 30 / 30 |
| Points | 5,254 | 3,155 |
| Observations | 20,825 | 12,117 |
| Mean track length | 3.96 | 3.84 |
| Mean reprojection error (per point) | 0.338 px | 0.414 px |
| Centre error, Sim(3)-aligned (pose_check.py): mean / median / max | 0.0136 / 0.0133 / 0.0228 | 0.0158 / 0.0158 / 0.0328 (17.png) |
| Rotation error (rot_error.py): median / max | max 0.71 deg (README) | 0.383 / 0.606 deg (3.png) |

- Chair numbers from the same pose_check.py on a copy of chair_spiral30 (its "COLMAP results exhaustive"); one run each, COLMAP versions differ.
- Max rotation error 0.61 deg < 2.0, so --rho0 2.0 (Ariyan's chair setting) is valid for LEGO unchanged.
- rot_error.py now takes the scene as argv[1] and uses all registered cameras (was hard-coded 22).
- Figure: figures/cameras_lego30_vs_lego_spiral30.png (plot_cameras.py), GT camera centres, random vs spiral.
- To ask Ariyan: is exhaustive enough, or also sequential matching (he ran both for the chair)?
- Next: known_rotation.py (fixed R, then --rot) with --point-ranges 500 on HiPerGator -> point sets for the 3D outline plot; then rotation_bounds.py --rho0 2.0 and mccormick_bnb.py (bilinear terms).

## 3D point sets on lego_spiral30 (2026-12-10)
- Run: run_sets_lego_spiral30.sh, on the laptop (no HiPerGator). Same settings as Ariyan's chair: mult, eps 3, 500 random points (seed 0), rho0 2.0. About 18 min of compute.
- Solver: plain HiGHS needed ~15 s per LP here (3172 + 3346 LPs), so fast_ranges.py solves the same LPs with schur_lp.py (interior point that eliminates the points; ~1 s per LP) and writes them into known_rotation.py's checkpoint. LPs it did not finish (36 fixed, 10 rot) were solved by HiGHS. Check against HiGHS: 294 fixed-R LPs, max difference 3.7e-8; 30 random +-2 deg LPs, 1.8e-8 (gauge units). The json's "solver" field still says highs-ipm.
- 1 gauge unit = 1.3402 scene units (gauge: 16.png origin, 14.png scale). All sizes below in scene units.

| | LEGO | chair (Ariyan) |
|---|---|---|
| point box diagonal, rotations fixed (median) | 0.413 | 0.413 |
| point box diagonal, rotations +-2 deg (median) | 5.25 | 4.44 |
| triangulated GT inside, fixed / +-2 deg | 500 / 500, 500 / 500 | 500 / 500, 500 / 500 |
| depth-map GT inside, fixed / +-2 deg | 463 / 489, 486 / 489 | 471 / 488, 482 / 488 |
| cameras with GT centre inside, fixed / +-2 deg | 27 / 29, 29 / 29 | 28 / 29, 29 / 29 |
| centre width, all axes, fixed / +-2 deg (median) | 0.203 / 1.83 | 0.185 / 1.79 |

- Fixed-R camera misses: 14.png (y), 17.png (y).
- Depth-map GT misses: the depth-map point is 0.12-6.4 from the triangulated one for all 26 (median over all points 0.008), so the depth lookup or the match is off there; 23 of 26 are 2- or 3-view points.
- 2-view points are the weak ones: one +-2 deg box has a diagonal above 1000 (practically unbounded).
- rotation_bounds.py did not shrink the +-2 deg box for any camera (theta stays 3.464 deg), so the assumed box sets the size, as on the chair.
- Joint 3D sets (60 of the 500 points, fixed R, 42 directions; 35 of 2520 directions missing): inner hull / box volume median 0.21, outer polytope / box 0.48, so the true set fills between about a fifth and a half of its box.
- Figures: figures/lego_points_sets_3d.png (poster style; 5 points at the 10/30/50/70/90% size quantiles), lego_points_overview.png, lego_points_sizes.png. Table: out_lego_spiral30/points_summary.md.

## Ariyan's new methods on lego_spiral30 (2026-12-10; code from origin/main a11ec1e, run from a scratch copy)
Camera centres, width of the widest axis (median over 29 cameras, scene units):

| method | LEGO | GT centre inside | chair |
|---|---|---|---|
| rotations fixed (exact) | 0.28 | 27 / 29 | |
| +-2 deg, linearised (known_rotation.py --rot) | 2.31 | 29 / 29 | 2.47 |
| +-2 deg, McCormick (mccormick_lp.py, depth 0.5) | 2.02 | 29 / 29 | 2.17 |
| +-1 deg, McCormick | 1.16 | 29 / 29 | 1.23 |

- +-1 deg is valid for LEGO (max true error 0.61 deg), but that is known from GT only.
- rot0.001 check run: one LP did not converge (dual residual 0.1); do not use that end.
- SLUE (order 2, COLMAP points, eps 3): PRELIMINARY. GT pose inside 5 / 28, 30.png solver failure, every camera "optimal_inaccurate" (feasible-pose check passed, max 0.79). The true pose fits all windows for only 1 / 29 cameras, because SLUE treats COLMAP's points as exact. Centre width 0.29.
- Output: out_lego_spiral30/mccormick/, out_lego_spiral30/slue/.
