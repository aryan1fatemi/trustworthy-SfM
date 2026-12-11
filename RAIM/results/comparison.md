# Camera sets: RAIM against the other methods

Width = widest side of a camera's centre box, median over cameras, scene units (cameras are 4.03 from the object). GT = ground truth, evaluation only. RAIM: I_REQ 1e-3, C_REQ 1e-3, P_KP 1e-6.

| method | LEGO width | LEGO centre in | LEGO rotation in | chair width | chair centre in | chair rotation in |
|---|---|---|---|---|---|---|
| Rotations fixed (exact LP) | 0.284 | 27 / 29 | - | 0.235 | 28 / 29 | - |
| ±2° linearised LP | 2.313 | 29 / 29 | 29 / 29 | 2.466 | 29 / 29 | 29 / 29 |
| ±2° McCormick | 2.020 | 29 / 29 | 29 / 29 | 2.174 | 29 / 29 | 29 / 29 |
| ±1° McCormick | 1.161 | 29 / 29 | 29 / 29 | 1.229 | 29 / 29 | 29 / 29 |
| SLUE (points exact) | 0.295 | 28 / 28 | - | 0.239 | 27 / 27 | - |
| RAIM, as in the paper (points exact) | 0.013 | 3 / 29 | 2 / 29 | 0.012 | 2 / 29 | 0 / 29 |
| RAIM, joint (our extension) | 0.152 | 29 / 29 | 29 / 29 | 0.063 | 26 / 29 | 10 / 29 |

SLUE's full pose (centre and rotation together) is inside for 5 / 28 (LEGO) and 3 / 27 (chair) solved cameras.

## RAIM settings

| scene | version | setting | width | centre in | rotation in | largest error / PL |
|---|---|---|---|---|---|---|
| lego | pnp | paper: I 1e-5, C 1e-5, P_KP 1e-4 | unavailable | - | - | - |
| lego | pnp | I 1e-3, C 1e-3, P_KP 1e-6 | 0.013 | 3 / 29 | 2 / 29 | 9.8 |
| lego | pnp | I 1e-5, C 1e-5, P_KP 1e-7 | 0.029 | 9 / 29 | 2 / 29 | 5.2 |
| lego | joint | paper: I 1e-5, C 1e-5, P_KP 1e-4 | unavailable | - | - | - |
| lego | joint | I 1e-3, C 1e-3, P_KP 1e-6 | 0.152 | 29 / 29 | 29 / 29 | 0.9 |
| lego | joint | I 1e-5, C 1e-5, P_KP 1e-7 | 0.190 | 29 / 29 | 29 / 29 | 0.8 |
| chair | pnp | paper: I 1e-5, C 1e-5, P_KP 1e-4 | unavailable | - | - | - |
| chair | pnp | I 1e-3, C 1e-3, P_KP 1e-6 | 0.012 | 2 / 29 | 0 / 29 | 14.4 |
| chair | pnp | I 1e-5, C 1e-5, P_KP 1e-7 | 0.020 | 3 / 29 | 0 / 29 | 5.8 |
| chair | joint | paper: I 1e-5, C 1e-5, P_KP 1e-4 | unavailable | - | - | - |
| chair | joint | I 1e-3, C 1e-3, P_KP 1e-6 | 0.063 | 26 / 29 | 10 / 29 | 1.8 |
| chair | joint | I 1e-5, C 1e-5, P_KP 1e-7 | 0.078 | 28 / 29 | 27 / 29 | 1.4 |

## 3D points (500, seed 0)

| scene | method | box diagonal (median) | triangulated GT in | depth-map GT in | no finite bound |
|---|---|---|---|---|---|
| lego | rotations fixed | 0.413 | 500 / 500 | 463 / 489 | 0 |
| lego | ±2° linearised | 5.252 | 500 / 500 | 486 / 489 | 0 |
| lego | RAIM joint | 0.834 | 500 / 500 | 485 / 489 | 75 |
| chair | rotations fixed | 0.413 | 500 / 500 | 471 / 488 | 0 |
| chair | ±2° linearised | 4.435 | 500 / 500 | 482 / 488 | 0 |
| chair | RAIM joint | 0.911 | 500 / 500 | 487 / 488 | 115 |
