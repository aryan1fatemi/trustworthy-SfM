#!/bin/bash
#SBATCH --job-name=budgetrot30
#SBATCH --output=budgetrot30_%j.out
#SBATCH --error=budgetrot30_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sfatemi@ufl.edu
#SBATCH --account=eel5840
#SBATCH --qos=eel5840-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
# Window set vs per-image budget with COLMAP rotations + rotation bounds, 30-view chair spiral: centre and rotation ranges.
#     sbatch run_budget_rot30.sh                    # box + single (unconditional) budget
#     sbatch run_budget_rot30.sh "box grouped"      # box + conditional (grouped) budget
# Range LPs are checkpointed in $OUT; resubmitting the same command skips the solved ones.
# Needs in $SRC: budget_rot_lp.py, budget_lp.py, known_rotation.py, geom.py, colmap_io.py, budget_inputs/
# (gt30_mesh.json, cond30_mu.json); $ROT from run_rotation30.sh; in $DATA: "COLMAP results exhaustive/", transforms.json.

set -euo pipefail

SRC=/home/sfatemi/Desktop/colmap/joint_sets
DATA=/blue/eel5840/sfatemi/chair_spiral30
MODEL="$DATA/COLMAP results exhaustive"
ROT=/blue/eel5840/sfatemi/rotation30_results/rot/chair_spiral30_COLMAP_results_exhaustive_rotation_bounds.json
OUT=/blue/eel5840/sfatemi/budget_rot30_results
PY=/blue/eel5840/sfatemi/envs/cuopt/bin/python
EPS=3                   # user window (px), the same for every detection
MODES=${1:-"box single"}
P=${SLURM_CPUS_PER_TASK:-8}

echo "host: $(hostname)   started: $(date)   cpus: $P"
mkdir -p "$OUT"
cd "$SRC"
"$PY" -u budget_rot_lp.py $MODES --scene "$DATA" --model "$MODEL" --rot "$ROT" --inputs "$SRC/budget_inputs" \
    --eps $EPS --procs $P --lp-time-limit 3600 --out "$OUT"
echo "finished: $(date)"
