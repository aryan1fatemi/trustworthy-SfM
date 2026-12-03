SET RESULTS - CHAIR, 30-VIEW SPIRAL
===================================
One subfolder per experiment. Each holds the raw outputs, a make_plots.py (run it inside the folder) and the plots.


colmapR_rotbox2deg_mult_eps3/
-----------------------------
Joint set with rotations, camera centres and all 5254 points unknown.

Setup
    rotations     R_i = R_COLMAP,i Exp(delta_i), |delta_i| <= 2 deg per axis (assumption; true errors <= 0.71 deg)
    windows       eps_ik = max(3, 1.5 r_ik) px per detection (r = COLMAP residual); all 20825 detections
    gauge         camera 22 = origin (rotation fixed), x of camera 20's centre = -1 (scale); 86 free centre coordinates
    outer bound   known_rotation.py --rot: one LP, linearised in delta with a slack covering the linearisation error
                  (valid outer bound on every range)
    inner bound   inner_bound.py: feasible scenes found by small exactly-checked steps from the COLMAP-rotation solution
                  (the true range reaches at least this far)
    fixed-R       exact LP with rotations fixed at COLMAP's (delta = 0): small, but not guaranteed to contain the truth

Results (medians over the 86 centre coordinates; scene units = NeRF world units, cameras 4.03 from the object;
         1 gauge unit = 1.170 scene units, the GT distance the gauge fixes)
                            width    GT inside
    fixed-R                 0.185    85 / 86   (misses 20.png y)
    inner bound             0.814    86 / 86   (not guaranteed)
    outer bound             1.786    86 / 86   (guaranteed under the assumptions)
    inner / outer           0.43 (IQR 0.34-0.49, range 0.19-0.67); lowest at the far end of the spiral (cameras 1-9)
    inner / fixed-R         4.3
    rotations               outer range = the full +-2 deg box for every camera and axis, except delta_x of 21 and 23
                            (slightly narrower); true delta inside 29 / 29
    inner-search extremes   rotations at the +-2 deg edge in 164 / 172 targets -> the assumed rotation box limits the set
    point ranges            not computed

Files
    chair_spiral30_COLMAP_results_exhaustive_known_rotation_30cams_rot.json        outer: centre + rotation ranges
    chair_spiral30_COLMAP_results_exhaustive_known_rotation_30cams_mult_eps3_rot.ranges.jsonl   outer: raw LP values
    chair_spiral30_COLMAP_results_exhaustive_rotation_bounds.json                  rotation box used (input)
    inner_mult_eps3.json, inner_mult_eps3.ranges.jsonl                              inner bounds (and fixed-R)
    centre_width_hist.png          histogram over cameras of the centre range width per axis (fixed-R, inner, outer)
    centre_ranges_per_camera.png   per camera and axis: outer and inner ranges and COLMAP's estimate, relative to the
                                   GT centre (scene units, camera 22's axes)
    rotation_ranges.png            per camera and axis: outer rotation range and the true rotation error (deg)

Caveats
    - The rotation box is an assumption, not derived from the data; the set's size follows it.
    - rotation_bounds.py assumed the true centres lie in the fixed-rotation boxes widened by 0.02.
    - Ranges are projections of one joint set: a combination of values from different ranges need not be feasible.
