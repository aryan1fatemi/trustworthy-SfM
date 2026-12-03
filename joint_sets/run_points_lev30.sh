#!/bin/bash
#SBATCH --job-name=ptlev30
#SBATCH --output=ptlev30_%j.out
#SBATCH --error=ptlev30_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sfatemi@ufl.edu
#SBATCH --account=eel5840
#SBATCH --qos=eel5840-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128gb
#SBATCH --time=24:00:00
# Same as run_points_pose30.sh steps 1-2 (centres of all 29 cameras + the same 500 points, seed 0), with the
# leverage-corrected windows instead of max(3, 1.5 r):
#     eps_ik = max(EPS0, 1.5 r_ik / (1 - 3 / (2 m_k)))      (geom.Scene.eps_list, scheme "lev"; no cap)
#     r_ik = COLMAP residual (px), m_k = detections of point k (leverage correction: x4 at 2, x2 at 3, x1.18 at 10)
#     EPS0 = 1 px: window median 1.00 px, mean 1.37 px (current scheme max(3, 1.5 r): 3.00 px)
#     sbatch run_points_lev30.sh
#   1. rotations fixed at COLMAP's      -> $OUT/fixedR
#   2. rotations unknown (same +-2 deg rotation box as before) -> $OUT/rot
# Checkpointed; resubmitting skips finished LPs. Needs in $SRC: known_rotation.py, geom.py (with the "lev" scheme),
# colmap_io.py.

set -euo pipefail

SRC=/home/sfatemi/Desktop/colmap/joint_sets
DATA=/blue/eel5840/sfatemi/chair_spiral30
MODEL="$DATA/COLMAP results exhaustive"
ROT=/blue/eel5840/sfatemi/rotation30_results/rot/chair_spiral30_COLMAP_results_exhaustive_rotation_bounds.json
OUT=/blue/eel5840/sfatemi/points_lev30_results
PY=/blue/eel5840/sfatemi/envs/cuopt/bin/python
NCAMS=30
SCHEME=lev
EPS0=1                  # pixel floor (user input)
NPOINTS=500
P=${SLURM_CPUS_PER_TASK:-8}

echo "host: $(hostname)   started: $(date)   cpus: $P"
mkdir -p "$OUT/fixedR" "$OUT/rot"
cd "$SRC"

echo "=== 1. rotations fixed at COLMAP's ($(date)) ==="
"$PY" -u known_rotation.py --scene "$DATA" --model "$MODEL" --n-cams $NCAMS --scheme $SCHEME --eps $EPS0 \
    --solver highs-ipm --procs $P --lp-time-limit 1800 \
    --point-ranges $NPOINTS --point-seed 0 --out "$OUT/fixedR"

echo "=== 2. rotations unknown ($(date)) ==="
"$PY" -u known_rotation.py --scene "$DATA" --model "$MODEL" --n-cams $NCAMS --scheme $SCHEME --eps $EPS0 \
    --solver highs-ipm --procs $P --lp-time-limit 1800 --rot "$ROT" --rot-ranges \
    --point-ranges $NPOINTS --point-seed 0 --out "$OUT/rot"

echo "finished: $(date)"
