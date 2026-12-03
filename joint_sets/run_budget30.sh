#!/bin/bash
#SBATCH --job-name=budget30
#SBATCH --output=budget30_%j.out
#SBATCH --error=budget30_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sfatemi@ufl.edu
#SBATCH --account=eel5840
#SBATCH --qos=eel5840-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
# Box vs single per-image budget vs grouped (well- / poorly-localised) budget, 30-view chair spiral.
#     sbatch run_budget30.sh                    # box + single (unconditional) budget
#     sbatch run_budget30.sh "box grouped"      # box + conditional (grouped) budget
# Needs in $SRC: budget_lp.py, geom.py, colmap_io.py and budget_inputs/ (gt30_mesh.json, cond30_mu.json,
# socp30_fixed.json); in $DATA: "COLMAP results exhaustive/" (with colmap_log.txt) and transforms.json.

set -euo pipefail

SRC=/home/sfatemi/Desktop/colmap/joint_sets
DATA=/blue/eel5840/sfatemi/chair_spiral30
MODEL="$DATA/COLMAP results exhaustive"
OUT=/blue/eel5840/sfatemi/budget30_results
PY=/blue/eel5840/sfatemi/envs/cuopt/bin/python
EPS=3                   # user window (px), the same for every detection
MODES=${1:-"box single"}
P=${SLURM_CPUS_PER_TASK:-8}

echo "host: $(hostname)   started: $(date)   cpus: $P"
mkdir -p "$OUT"
cd "$SRC"
"$PY" -u budget_lp.py $MODES --scene "$DATA" --model "$MODEL" --inputs "$SRC/budget_inputs" \
    --eps $EPS --procs $P --out "$OUT"
echo "finished: $(date)"
