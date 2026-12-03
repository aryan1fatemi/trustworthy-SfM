# 500 random 3D points (seed 0), chair spiral 30 -- windows max(1, 1.5 r / (1 - 3/(2m)))

Boxes from the joint LP (all cameras and all 5254 points unknown; windows max(1 px, 1.5 r / (1 - 3 / (2 m))) (scheme lev)). Sizes in scene units (cameras are 4.03 from the object; the object is about 2 units across). Axes: camera 22's frame (z = its viewing direction).

| setup | size x | size y | size z | box diagonal | GT inside (triangulated) | GT inside (depth map) |
|---|---|---|---|---|---|---|
| rotations fixed at COLMAP's | 0.038 | 0.038 | 0.115 | 0.140 | 500 / 500 | 465 / 488 |
| rotations unknown ±2° (outer, guaranteed) | 1.087 | 1.157 | 3.329 | 4.113 | 500 / 500 | 482 / 488 |

medians over the 500 points; ratio rotations unknown / fixed: 28.4 / 28.9 / 29.1 (per axis)
COLMAP's point error (for scale): 0.0252 vs triangulated GT, 0.0276 vs depth-map GT (median, scene units).
Triangulated GT: largest reprojection error over a point's detections, median 0.23 px, 95th pct 1.97 px.
Depth-map GT available for 488 / 500 points (depth discontinuity filter). Depth-map points differ from the triangulated ones by 0.0040 (median): the depth GT carries a small shared bias, so the triangulated GT is the relevant one for coverage.
Depth-map GT outside the rotations unknown ±2° (outer, guaranteed) boxes: 6 points; views [2]; their depth-map point is 0.44-1.61 from the triangulated one (median over all points 0.004): a large gap means the depth lookup hit another surface or the detections are a wrong match; a small gap is a genuine miss of the set.
Depth-map GT outside the rotations fixed at COLMAP's boxes: 23 points; views [2, 3, 4, 7, 10]; their depth-map point is 0.00-9.42 from the triangulated one (median over all points 0.004): a large gap means the depth lookup hit another surface or the detections are a wrong match; a small gap is a genuine miss of the set.
