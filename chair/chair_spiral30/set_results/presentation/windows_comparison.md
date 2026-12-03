# Window construction: max(3, 1.5 r) vs max(1, 1.5 r / (1 - 3/(2m))), chair spiral 30

Camera centers (29 free cameras, 86 free coordinates); median range width in scene units. GT used for evaluation only.

| setup | windows | median width | GT inside: coordinates | GT inside: cameras |
|---|---|---|---|---|
| A rotations = GT (ablation) | max(3, 1.5 r) | 0.180 | 86 / 86 | 29 / 29 |
| A rotations = GT (ablation) | max(1, 1.5 r/(1-h)) | 0.057 | 86 / 86 | 29 / 29 |
| B rotations = COLMAP's | max(3, 1.5 r) | 0.185 | 85 / 86 | 28 / 29 |
| B rotations = COLMAP's | max(1, 1.5 r/(1-h)) | 0.060 | 74 / 86 | 17 / 29 |
| C rotations unknown +-2 deg (outer) | max(3, 1.5 r) | 1.786 | 86 / 86 | 29 / 29 |
| C rotations unknown +-2 deg (outer) | max(1, 1.5 r/(1-h)) | 1.633 | 86 / 86 | 29 / 29 |

500 points (box diagonal, median): B 0.41 -> 0.14, C 4.4 -> 4.1; triangulated GT inside 500 / 500 in all four.

- A: the new windows hold (GT inside everywhere) and shrink the sets 3.2x.
- B: same size as A but shifted by COLMAP's rotation error; with tight windows the shift exceeds the set -> 12 coordinates miss.
  Fixing the rotations at COLMAP's cannot be relied on to contain GT.
- C: the only setup with a guarantee; the new windows gain 9% because the assumed +-2 deg rotation box sets the size.
  Shrinking C requires narrowing the rotation bound from the data, not tighter windows.
