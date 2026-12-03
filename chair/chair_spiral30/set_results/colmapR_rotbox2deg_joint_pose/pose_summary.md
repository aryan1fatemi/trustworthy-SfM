# Joint pose regions, rotations unknown (R = R_COLMAP Exp(delta), |delta_a| <= 2 deg), chair spiral 30

Server run joint_pose_rot.py: 104 directions in (C, delta) per camera; outer = linearised LP with certified slack; feasible poses = trust-region search, every one checked exactly (largest row violation -9.1e-07 <= 0).

Widths: Q_out = outer (contains every feasible pose); feas = spread of the 104 feasible poses found (each one is consistent; the true range is at least this wide). Centers in scene units, rotations in degrees.

| camera | | C_x | C_y | C_z | δ_x | δ_y | δ_z | GT in Q_out | GT δ (deg) |
|---|---|---|---|---|---|---|---|---|---|
| 21.png | Q_out | 0.62 | 0.40 | 0.65 | 3.63 | 4.00 | 4.00 | True | -0.18 / -0.07 / -0.01 |
| | feas | 0.28 | 0.27 | 0.18 | 3.62 | 4.00 | 3.32 | | |
| 13.png | Q_out | 2.59 | 2.00 | 2.13 | 4.00 | 4.00 | 4.00 | True | -0.13 / -0.38 / -0.16 |
| | feas | 1.14 | 0.94 | 1.21 | 4.00 | 4.00 | 4.00 | | |
| 2.png | Q_out | 6.98 | 5.18 | 3.33 | 4.00 | 4.00 | 4.00 | True | -0.31 / -0.52 / 0.05 |
| | feas | 1.45 | 1.23 | 1.54 | 4.00 | 4.00 | 4.00 | | |
| 7.png | Q_out | 1.06 | 5.17 | 3.92 | 4.00 | 4.00 | 4.00 | True | -0.43 / -0.50 / 0.04 |
| | feas | 0.49 | 1.51 | 1.83 | 4.00 | 4.00 | 4.00 | | |
| 28.png | Q_out | 1.74 | 1.43 | 1.35 | 4.00 | 4.00 | 4.00 | True | -0.14 / 0.07 / 0.05 |
| | feas | 0.89 | 0.78 | 0.69 | 4.00 | 4.00 | 4.00 | | |

## Center-rotation coupling

Correlation between center and rotation components over the 104 feasible poses of each camera (|r| near 1: moving the center along that axis is compensated by a rotation about the other axis). The outer region does not show the coupling: its 2D projections fill 93-99% of their bounding box, because the linearisation slack inflates every direction.

| camera | C_x,δ_x | C_x,δ_y | C_x,δ_z | C_y,δ_x | C_y,δ_y | C_y,δ_z | C_z,δ_x | C_z,δ_y | C_z,δ_z | most coupled |
|---|---|---|---|---|---|---|---|---|---|---|
| 21.png | -0.17 | 0.98 | 0.17 | -0.99 | 0.19 | -0.02 | 0.05 | -0.45 | -0.03 | C_y, δ_x (r = -0.99) |
| 13.png | -0.49 | 0.39 | -0.13 | -0.59 | 0.40 | 0.41 | 0.78 | -0.67 | -0.14 | C_z, δ_x (r = 0.78) |
| 2.png | 0.07 | 0.51 | 0.02 | -0.06 | -0.49 | -0.41 | 0.40 | 0.71 | 0.12 | C_z, δ_y (r = 0.71) |
| 7.png | -0.12 | -0.68 | -0.96 | -0.49 | -0.15 | -0.18 | 0.70 | 0.11 | 0.07 | C_x, δ_z (r = -0.96) |
| 28.png | 0.10 | 0.80 | -0.22 | -0.69 | -0.46 | -0.47 | 0.57 | 0.73 | 0.33 | C_x, δ_y (r = 0.80) |
