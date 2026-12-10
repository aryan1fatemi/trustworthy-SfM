# 500 random 3D points (seed 0), LEGO spiral 30

Boxes from the joint LP: 30 cameras, all 3155 points unknown, windows max(3, 1.5 r) px. Scene units (cameras are 4.03 from the object, object radius at most 1.30). Axes: camera 16.png's frame (z = its viewing direction); scale fixed by camera 14.png; 1 gauge unit = 1.3402 scene units.

| setup | size x | size y | size z | box diagonal | GT inside (triangulated) | GT inside (depth map) | unbounded |
|---|---|---|---|---|---|---|---|
| rotations fixed at COLMAP's | 0.125 | 0.138 | 0.319 | 0.413 | 500 / 500 | 463 / 489 | 0 |
| rotations unknown ±2° (outer) | 1.738 | 2.057 | 3.750 | 5.252 | 500 / 500 | 486 / 489 | 0 |

Sizes are medians over the points. COLMAP's point error (median): 0.0212 vs triangulated GT, 0.0238 vs depth-map GT.
Triangulated GT, largest reprojection error over a point's detections: median 0.36 px, 95th pct 1.83 px, max 4.5 px.
Rotations unknown / fixed, median size ratio per axis: 12.8 / 13.6 / 12.0.
rotations fixed at COLMAP's: depth-map GT outside for 26 points; views {2: 16, 3: 7, 4: 2, 5: 1}; ids [16, 24, 61, 77, 147, 219, 555, 779, 1130, 1141, 1411, 1543] ...
rotations unknown ±2° (outer): depth-map GT outside for 3 points; views {2: 3}; ids [24, 77, 779]

## Camera centres

| setup | median width (scene units) | GT inside: coordinates | GT inside: cameras |
|---|---|---|---|
| rotations fixed at COLMAP's | 0.203 | 84 / 86 | 27 / 29 (misses 14.png y, 17.png y) |
| rotations unknown ±2° (outer) | 1.834 | 86 / 86 | 29 / 29 |

## Joint 3D sets (rotations fixed, 60 of the 500 points, 42 directions each)

Inner hull / box volume: median 0.21 (range 0.02-0.54). Inner hull / outer polytope volume: median 0.43.
Triangulated GT inside the outer polytope: 60 / 60.
