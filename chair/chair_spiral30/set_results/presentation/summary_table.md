# Camera-center sets, chair spiral 30 (29 free cameras, 86 free center coordinates)

Windows eps_ik = max(3, 1.5 r_ik) px on all 20825 detections; all 5254 points unknown; gauge: camera 22 = origin, x of camera 20 = -1. Widths: median over cameras, scene units (cameras are 4.03 from the object).

| setup | width x | width y | width z | width (all) | GT inside: coordinates | GT inside: cameras (all 3) | what the set means |
|---|---|---|---|---|---|---|---|
| A  rotations = GT (ablation) | 0.161 | 0.156 | 0.221 | **0.180** | 86 / 86 | 29 / 29 | exact at GT rotations (not available in practice) |
| B  rotations = COLMAP's | 0.164 | 0.160 | 0.228 | **0.185** | 85 / 86 | 28 / 29 | exact at COLMAP's rotations; GT not guaranteed |
| C  rotations unknown ±2°: inner | 0.814 | 0.774 | 0.836 | **0.814** | 86 / 86 | 29 / 29 | every endpoint is a checked feasible scene (true range reaches at least this far) |
| C  rotations unknown ±2°: outer | 1.791 | 1.711 | 1.788 | **1.786** | 86 / 86 | 29 / 29 | contains every feasible value: GT guaranteed under the assumptions |

COLMAP's error (for scale): center median 0.026 (max 0.079) scene units; rotation median 0.38 deg (max 0.71).
Rotation ranges in C: the full +-2 deg box for every camera and axis except delta_x of 21 and 23; true rotation inside 29 / 29.
Ratios (median per coordinate): B / A 1.03, inner / outer 0.43, inner / B 4.3, outer / A 11.0.
Earlier budget ablation (GT rotations, fixed eps = 3 px, 'far' detections removed with the mesh GT): per-image budget Delta_i shrinks the box ranges to 0.905x (median), GT inside 29 / 29.

## Joint center regions (3 cameras; 42 directions; scene units)

| camera | set | per-axis widths x / y / z | principal widths | equal-volume cube side | GT inside |
|---|---|---|---|---|---|
| 21.png | A outer polytope (exact LP, rotations = GT) | 0.040 / 0.027 / 0.149 | 0.149 / 0.042 / 0.031 | 0.049 | True |
| 21.png | A hull of maximisers | 0.040 / 0.027 / 0.149 | 0.149 / 0.040 / 0.026 | 0.040 | True |
| 21.png | B outer polytope (rotations = COLMAP's) | 0.042 / 0.031 / 0.147 | 0.147 / 0.045 / 0.034 | 0.052 | True |
| 21.png | B hull of maximisers | 0.042 / 0.031 / 0.147 | 0.147 / 0.041 / 0.030 | 0.042 | True |
| 21.png | C outer polytope (rotations unknown) | 0.618 / 0.405 / 0.647 | 0.784 / 0.775 / 0.480 | 0.523 | True |
| 21.png | C hull of checked feasible centers | 0.269 / 0.271 / 0.170 | 0.331 / 0.329 / 0.155 | 0.194 | True |
| 13.png | A outer polytope (exact LP, rotations = GT) | 0.238 / 0.216 / 0.234 | 0.335 / 0.241 / 0.064 | 0.132 | True |
| 13.png | A hull of maximisers | 0.238 / 0.216 / 0.234 | 0.331 / 0.236 / 0.054 | 0.103 | True |
| 13.png | B outer polytope (rotations = COLMAP's) | 0.244 / 0.219 / 0.240 | 0.342 / 0.246 / 0.071 | 0.138 | True |
| 13.png | B hull of maximisers | 0.244 / 0.219 / 0.240 | 0.336 / 0.243 / 0.059 | 0.107 | True |
| 13.png | C outer polytope (rotations unknown) | 2.594 / 1.996 / 2.132 | 3.399 / 1.576 / 1.020 | 1.341 | True |
| 2.png | A outer polytope (exact LP, rotations = GT) | 0.610 / 0.433 / 0.313 | 0.772 / 0.335 / 0.178 | 0.251 | True |
| 2.png | A hull of maximisers | 0.610 / 0.433 / 0.313 | 0.771 / 0.307 / 0.038 | 0.160 | True |
| 2.png | B outer polytope (rotations = COLMAP's) | 0.622 / 0.442 / 0.327 | 0.788 / 0.348 / 0.182 | 0.259 | True |
| 2.png | B hull of maximisers | 0.622 / 0.442 / 0.327 | 0.786 / 0.310 / 0.038 | 0.166 | True |
| 2.png | C outer polytope (rotations unknown) | 6.984 / 5.180 / 3.326 | 8.860 / 3.798 / 2.117 | 2.953 | True |

Outer polytope = intersection of the 42 supporting half-spaces (contains the joint region). Hull of maximisers (A, B): every point has a completion (convex set). C hull: only its vertices are proven feasible (set not convex); computed for 21.png only (the run was stopped).
