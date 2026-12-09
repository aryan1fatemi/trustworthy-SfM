# RAIM baseline

Protection levels (Bruvik et al., "Protection Levels for Vision-Based Pose Estimation", arXiv 2608.10023, Algorithm 1) on our
COLMAP reconstructions. Own implementation; nothing outside this folder is changed.

| file | what it is |
|---|---|
| `raim.py` | the method: `--mode pnp` (the paper's: one camera, points exact) and `--mode joint` (our extension: all cameras and points) |
| `run_all.sh` | both modes, three risk settings, LEGO and chair (about 1 minute) |
| `fault_rate.py` | evaluation with GT: how often a detection is faulty |
| `compare.py` | table and figures against the set-based methods and SLUE (needs `origin/main` fetched) |
| `raim_vs_lp.py`, `RAIM_vs_LP.pdf` | RAIM against the McCormick LP, camera by camera (2 pages) |
| `lp_assumptions.py` | evaluation with GT: do the LP's windows and depth range hold at the true cameras? |
| `results/` | all outputs, `comparison.md` is the summary; `slue_chair_spiral30.json` is Ariyan's `SLUE/slue.py` (order 2) on the chair |
| `RAIM_report.pdf` | 3-page report |

`geom.py`, `colmap_io.py` are copies from `SLUE/` (origin/main a11ec1e). Requirements: numpy, scipy, matplotlib.
