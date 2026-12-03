#!/bin/bash
#SBATCH --job-name=jcrot30
#SBATCH --output=jcrot30_%j.out
#SBATCH --error=jcrot30_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sfatemi@ufl.edu
#SBATCH --account=eel5840
#SBATCH --qos=eel5840-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96gb
#SBATCH --time=24:00:00
# Joint center region of cameras 21, 13, 2 with rotations unknown (+-2 deg box), chair spiral 30.
#     sbatch run_joint_center_rot.sh
# Outer (linearised LP) and inner (exactly-checked search) support values in 42 directions per camera.
# Checkpointed in $OUT/joint_center_rot.jsonl; resubmitting skips finished tasks.
# Needs in $SRC: joint_center_rot.py, inner_bound.py, known_rotation.py, geom.py, colmap_io.py.

set -euo pipefail

SRC=/home/sfatemi/Desktop/colmap/joint_sets
DATA=/blue/eel5840/sfatemi/chair_spiral30
MODEL="$DATA/COLMAP results exhaustive"
ROT=/blue/eel5840/sfatemi/rotation30_results/rot/chair_spiral30_COLMAP_results_exhaustive_rotation_bounds.json
OUT=/blue/eel5840/sfatemi/joint_center_rot30_results
PY=/blue/eel5840/sfatemi/envs/cuopt/bin/python
P=${SLURM_CPUS_PER_TASK:-8}

echo "host: $(hostname)   started: $(date)   cpus: $P"
mkdir -p "$OUT"
cd "$SRC"
JOINT_SETS_SRC="$SRC" "$PY" -u joint_center_rot.py --scene "$DATA" --model "$MODEL" --rot "$ROT" \
    --cams 21.png 13.png 2.png --part both --scheme mult --eps 3 --tau 0.05 --rho-deg 0.2 --iters 40 \
    --procs $P --lp-time-limit 1800 --out "$OUT"
echo "finished: $(date)"
