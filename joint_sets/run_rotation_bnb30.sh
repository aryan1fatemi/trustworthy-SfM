#!/bin/bash
#SBATCH --job-name=rotbnb30
#SBATCH --output=rotbnb30_%j.out
#SBATCH --error=rotbnb30_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sfatemi@ufl.edu
#SBATCH --account=eel5840
#SBATCH --qos=eel5840-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64gb
#SBATCH --time=24:00:00
# Rotation bounds from the eps windows alone (rotation search, Hartley & Kahl 2009), 30-view chair spiral.
#     sbatch run_rotation_bnb30.sh
# Per camera pair: branch and bound over the relative rotation; X and C stay unknown (one LP per cube).
# Absolute bounds: shortest path of pair bounds from the gauge camera. No starting rotation box (H0 = 180 deg).
# Needs in $DATA: "COLMAP results exhaustive/" and transforms.json (GT, evaluation only).

set -euo pipefail

SRC=/home/sfatemi/Desktop/colmap/joint_sets     # rotation_bnb.py, geom.py, colmap_io.py
DATA=/blue/eel5840/sfatemi/chair_spiral30
MODEL="$DATA/COLMAP results exhaustive"
OUT=/blue/eel5840/sfatemi/rotation_bnb30_results
PY=/blue/eel5840/sfatemi/envs/cuopt/bin/python
NCAMS=30
SCHEME=mult
EPS=3
H0=180                  # deg, half-width of the first cube (180 = all rotations)
HMIN=0.05               # deg, smallest cube half-width (the bound overshoots by at most ~sqrt(3)*HMIN)
MAXNODES=50000          # per pair (~0.1 s per cube with ~900 matches; at the limit the bound is still valid)
MINMATCH=30             # pairs with fewer shared tracks are not used
PAIRS_PER_CAM=6         # each camera's pairs with the most shared tracks
P=${SLURM_CPUS_PER_TASK:-8}

echo "host: $(hostname)   started: $(date)   cpus: $P"
mkdir -p "$OUT"
cd "$SRC"

"$PY" -u rotation_bnb.py --scene "$DATA" --model "$MODEL" --n-cams $NCAMS --scheme $SCHEME --eps $EPS \
    --h0 $H0 --h-min $HMIN --max-nodes $MAXNODES --min-matches $MINMATCH \
    --max-pairs-per-camera $PAIRS_PER_CAM --procs $P --out "$OUT"

echo "finished: $(date)"
