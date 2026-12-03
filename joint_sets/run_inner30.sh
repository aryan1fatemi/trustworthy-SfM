#!/bin/bash
#SBATCH --job-name=inner30
#SBATCH --output=inner30_%j.out
#SBATCH --error=inner30_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sfatemi@ufl.edu
#SBATCH --account=eel5840
#SBATCH --qos=eel5840-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
# Inner bound on the window set with unknown rotations, 30-view chair spiral (same windows and rotation box as the
# outer run of run_rotation30.sh step 3). Compares inner centre ranges with the outer (linearised) ones.
#     sbatch run_inner30.sh
# Targets are checkpointed in $OUT; resubmitting skips the finished ones.
# Needs in $SRC: inner_bound.py, known_rotation.py, geom.py, colmap_io.py; $ROT and $OUTER from run_rotation30.sh.

set -euo pipefail

SRC=/home/sfatemi/Desktop/colmap/joint_sets
DATA=/blue/eel5840/sfatemi/chair_spiral30
MODEL="$DATA/COLMAP results exhaustive"
ROT=/blue/eel5840/sfatemi/rotation30_results/rot/chair_spiral30_COLMAP_results_exhaustive_rotation_bounds.json
OUTER=/blue/eel5840/sfatemi/rotation30_results/rot/chair_spiral30_COLMAP_results_exhaustive_known_rotation_30cams_rot.json
OUT=/blue/eel5840/sfatemi/inner30_results
PY=/blue/eel5840/sfatemi/envs/cuopt/bin/python
SCHEME=mult             # same windows as the outer run
EPS=3
TAU=0.05                # step: centres and points move at most this much per LP (gauge units)
RHO=0.2                 # step: each rotation component changes at most this much per LP (deg)
ITERS=40
P=${SLURM_CPUS_PER_TASK:-8}

echo "host: $(hostname)   started: $(date)   cpus: $P"
mkdir -p "$OUT"
cd "$SRC"
"$PY" -u inner_bound.py --scene "$DATA" --model "$MODEL" --rot "$ROT" --outer "$OUTER" --scheme $SCHEME --eps $EPS \
    --tau $TAU --rho-deg $RHO --iters $ITERS --procs $P --lp-time-limit 1800 --out "$OUT"
echo "finished: $(date)"
