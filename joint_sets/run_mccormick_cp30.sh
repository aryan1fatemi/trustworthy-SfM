#!/bin/bash
#SBATCH --job-name=mccormick_cp30
#SBATCH --output=mccormick_cp30_%j.out
#SBATCH --error=mccormick_cp30_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sfatemi@ufl.edu
#SBATCH --account=eel5840
#SBATCH --qos=eel5840-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64gb
#SBATCH --time=06:00:00
# Joint McCormick LP on the chair spiral with the rotation bounds from cp_rotation.py instead of +-1 deg.
#     sbatch run_mccormick_cp30.sh
# Needs in $SRC: mccormick_lp.py, geom.py, colmap_io.py, cp_rot_plain.json, cp_rot_sigma.json.
# views2 = all points (as the +-1 deg run); views3 = points seen in 2 views left out (some break the depth range).

set -euo pipefail

SRC=/home/sfatemi/Desktop/colmap/joint_sets
DATA=/blue/eel5840/sfatemi/chair_spiral30
MODEL="$DATA/COLMAP results exhaustive"
OUT=/blue/eel5840/sfatemi/mccormick30_cp_results
PY=/blue/eel5840/sfatemi/envs/cuopt/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
P=$(( ${SLURM_CPUS_PER_TASK:-8} / 2 ))

cd "$SRC"
for f in cp_rot_plain.json cp_rot_sigma.json; do
    [ -s "$f" ] || { echo "missing $SRC/$f (run cp_rotation.py first)"; exit 1; }
done
mkdir -p "$OUT"
cp cp_rot_plain.json cp_rot_sigma.json "$OUT/"
echo "host: $(hostname)   started: $(date)   processes: $P"

run () {                # name, minimum views, rotation arguments
    local name=$1 views=$2; shift 2
    if [ -s "$OUT/$name.json" ]; then echo "== $name: done already"; return; fi
    echo "== $name   $(date)"
    "$PY" -u mccormick_lp.py --scene "$DATA" --model "$MODEL" --scheme mult --eps 3 --depth 0.5 --min-views "$views" \
        --procs "$P" --out "$OUT/$name.json" "$@"
}
for v in 2 3; do
    run "cp_plain_views$v" $v --rot-json cp_rot_plain.json
    run "cp_sigma_views$v" $v --rot-json cp_rot_sigma.json
done
run rot1_views3 3 --rot-deg 1           # reference for views3
echo "finished: $(date)"
