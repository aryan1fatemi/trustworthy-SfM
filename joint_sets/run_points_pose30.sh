#!/bin/bash
#SBATCH --job-name=ptpose30
#SBATCH --output=ptpose30_%j.out
#SBATCH --error=ptpose30_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sfatemi@ufl.edu
#SBATCH --account=eel5840
#SBATCH --qos=eel5840-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128gb
#SBATCH --time=48:00:00
# Chair spiral 30, windows eps_ik = max(3, 1.5 r_ik) px (scheme mult), rotations R_i = R_COLMAP,i Exp(delta_i) with
# delta_i in the rotation box of run_rotation30.sh step 2.
#     sbatch run_points_pose30.sh
#   1. known_rotation.py --rot   point boxes of 500 random points (seed 0) + centre and rotation ranges   (outer, guaranteed)
#   2. known_rotation.py         the same 500 points with rotations fixed at COLMAP's                    (exact LP, not guaranteed)
#   3. joint_pose_rot.py         joint centre and joint pose (centre + rotation, 6D) regions of a few cameras:
#                                outer support values (guaranteed) and exactly-checked feasible poses (heuristic search)
# Steps 1-2 reuse the solved centre / rotation LPs of run_rotation30.sh (same settings: copied checkpoints), so only the
# point LPs are new. Every step is checkpointed in $OUT; resubmitting skips finished LPs.
# Needs in $SRC: known_rotation.py, joint_pose_rot.py, inner_bound.py, geom.py, colmap_io.py.

set -euo pipefail

SRC=/home/sfatemi/Desktop/colmap/joint_sets
DATA=/blue/eel5840/sfatemi/chair_spiral30
MODEL="$DATA/COLMAP results exhaustive"
OLD=/blue/eel5840/sfatemi/rotation30_results                 # run_rotation30.sh output
ROT="$OLD/rot/chair_spiral30_COLMAP_results_exhaustive_rotation_bounds.json"
OUT=/blue/eel5840/sfatemi/points_pose30_results
PY=/blue/eel5840/sfatemi/envs/cuopt/bin/python
NCAMS=30
SCHEME=mult
EPS=3
NPOINTS=500
CAMS="21.png 13.png 2.png 7.png 28.png"                       # not 22.png (gauge origin)
P=${SLURM_CPUS_PER_TASK:-8}

echo "host: $(hostname)   started: $(date)   cpus: $P"
mkdir -p "$OUT/rot" "$OUT/fixedR" "$OUT/pose"
cd "$SRC"
CK=chair_spiral30_COLMAP_results_exhaustive_known_rotation_${NCAMS}cams_${SCHEME}_eps${EPS}
for d in rot fixedR; do                                      # reuse the earlier centre / rotation LPs
    s="$CK"; [ $d = rot ] && s="${CK}_rot"
    if [ -f "$OLD/$d/$s.ranges.jsonl" ] && [ ! -f "$OUT/$d/$s.ranges.jsonl" ]; then
        cp "$OLD/$d/$s.ranges.jsonl" "$OUT/$d/" && echo "reusing $OLD/$d/$s.ranges.jsonl"
    fi
done

echo "=== 1. rotations unknown: $NPOINTS point boxes ($(date)) ==="
"$PY" -u known_rotation.py --scene "$DATA" --model "$MODEL" --n-cams $NCAMS --scheme $SCHEME --eps $EPS \
    --solver highs-ipm --procs $P --lp-time-limit 1800 --rot "$ROT" --rot-ranges \
    --point-ranges $NPOINTS --point-seed 0 --out "$OUT/rot"

echo "=== 2. rotations fixed at COLMAP's: the same $NPOINTS points ($(date)) ==="
"$PY" -u known_rotation.py --scene "$DATA" --model "$MODEL" --n-cams $NCAMS --scheme $SCHEME --eps $EPS \
    --solver highs-ipm --procs $P --lp-time-limit 1800 \
    --point-ranges $NPOINTS --point-seed 0 --out "$OUT/fixedR"

echo "=== 3. joint centre / pose regions: $CAMS ($(date)) ==="
"$PY" -u joint_pose_rot.py --scene "$DATA" --model "$MODEL" --rot "$ROT" --cams $CAMS --n-cams $NCAMS \
    --scheme $SCHEME --eps $EPS --random 20 --tau 0.05 --rho-deg 0.2 --iters 40 \
    --procs $P --lp-time-limit 1800 --out "$OUT/pose"

echo "finished: $(date)"
