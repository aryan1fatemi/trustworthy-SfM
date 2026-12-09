#!/bin/bash
#SBATCH --job-name=mccormick30
#SBATCH --output=mccormick30_%j.out
#SBATCH --error=mccormick30_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sfatemi@ufl.edu
#SBATCH --account=eel5840
#SBATCH --qos=eel5840-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64gb
#SBATCH --time=06:00:00
# Joint McCormick LP (mccormick_lp.py) on the 30-view chair spiral: rotations, centres and all points unknown.
#     sbatch run_mccormick_lp30.sh
# Needs in $SRC: mccormick_lp.py, geom.py, colmap_io.py. A resubmit skips settings whose json exists.

set -euo pipefail

SRC=/home/sfatemi/Desktop/colmap/joint_sets
DATA=/blue/eel5840/sfatemi/chair_spiral30
MODEL="$DATA/COLMAP results exhaustive"
OUT=/blue/eel5840/sfatemi/mccormick30_results
PY=/blue/eel5840/sfatemi/envs/cuopt/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
P=$(( ${SLURM_CPUS_PER_TASK:-8} / 2 ))

run () {                # name, rotation bound per axis (deg), depth range (fraction of COLMAP's depth)
    if [ -s "$OUT/$1.json" ]; then echo "== $1: done already"; return; fi
    echo "== $1   $(date)"
    "$PY" -u mccormick_lp.py --scene "$DATA" --model "$MODEL" --scheme mult --eps 3 --rot-deg "$2" --depth "$3" \
        --procs "$P" --out "$OUT/$1.json"
}

echo "host: $(hostname)   started: $(date)   processes: $P"
mkdir -p "$OUT"
cd "$SRC"
run rot1_depth50      1     0.5     # main run
run rot1_depth25      1     0.25    # does the depth range matter?
run rot0.606_depth50  0.606 0.5     # bound the size of Lego spiral's largest error (illustration, not CP)
run rot2_depth50      2     0.5     # same angle as the poster
run rot0.001_depth50  0.001 0.5     # check: should match the fixed-rotation sets
echo "finished: $(date)"
