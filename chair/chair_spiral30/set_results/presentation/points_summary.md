# 500 random 3D points (seed 0), chair spiral 30

Boxes from the joint LP (all cameras and all 5254 points unknown; windows max(3, 1.5 r) px). Sizes in scene units (cameras are 4.03 from the object; the object is about 2 units across). Axes: camera 22's frame (z = its viewing direction).

| setup | size x | size y | size z | box diagonal | GT inside (triangulated) | GT inside (depth map) |
|---|---|---|---|---|---|---|
| rotations fixed at COLMAP's | 0.107 | 0.104 | 0.347 | 0.413 | 500 / 500 | 471 / 488 |
| rotations unknown ±2° (outer, guaranteed) | 1.156 | 1.228 | 3.562 | 4.435 | 500 / 500 | 482 / 488 |

medians over the 500 points; ratio rotations unknown / fixed: 10.8 / 11.1 / 10.5 (per axis)
COLMAP's point error (for scale): 0.0252 vs triangulated GT, 0.0276 vs depth-map GT (median, scene units).
Triangulated GT: largest reprojection error over a point's detections, median 0.23 px, 95th pct 1.97 px (the windows are at least 3 px).
Depth-map GT available for 488 / 500 points (depth discontinuity filter). Depth-map points differ from the triangulated ones by 0.0040 (median): the depth GT carries a small shared bias, so the triangulated GT is the relevant one for coverage.
Depth-map GT outside the rotations unknown ±2° (outer, guaranteed) boxes: 6 points; views [2]; their depth-map point is 0.44-1.61 from the triangulated one (median over all points 0.004), i.e. the depth lookup hit another surface or the detections are a wrong match, so that 'GT' does not satisfy the windows.
Depth-map GT outside the rotations fixed at COLMAP's boxes: 17 points; views [2, 10]; their depth-map point is 0.04-9.42 from the triangulated one (median over all points 0.004), i.e. the depth lookup hit another surface or the detections are a wrong match, so that 'GT' does not satisfy the windows.
