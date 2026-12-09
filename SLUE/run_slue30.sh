#!/bin/bash
#SBATCH --job-name=slue30
#SBATCH --output=slue30_%j.out
#SBATCH --error=slue30_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=sfatemi@ufl.edu
#SBATCH --account=eel5840
#SBATCH --qos=eel5840-b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64gb
#SBATCH --time=12:00:00
# SLUE baseline (slue.py) on the 30-view chair spiral.      sbatch run_slue30.sh
# Needs in $SRC: slue.py, geom.py, colmap_io.py; in the environment: cvxpy with CLARABEL (or MOSEK).
# A resubmit skips finished settings. epsilon is an input (default 3 px): EPS=2 sbatch run_slue30.sh

set -euo pipefail

SRC=/home/sfatemi/Desktop/colmap/SLUE
DATA=/blue/eel5840/sfatemi/chair_spiral30
MODEL="$DATA/COLMAP results exhaustive"
EPS=${EPS:-3}            # px, same windows as our LPs (scheme mult)
OUT=/blue/eel5840/sfatemi/slue30_results/eps$EPS
PY=/blue/eel5840/sfatemi/envs/cuopt/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
P=${SLURM_CPUS_PER_TASK:-8}

cd "$SRC"
"$PY" -c "import cvxpy; assert 'CLARABEL' in cvxpy.installed_solvers(), cvxpy.installed_solvers()" \
    || { echo "cvxpy with CLARABEL is missing: $PY -m pip install cvxpy clarabel"; exit 1; }
mkdir -p "$OUT"
echo "host: $(hostname)   started: $(date)   processes: $P"

run () {                # name, then slue.py arguments
    local name=$1; shift
    if [ -s "$OUT/$name.json" ]; then echo "== $name: done already"; return; fi
    echo "== $name   $(date)"
    "$PY" -u slue.py --scene "$DATA" --model "$MODEL" --eps "$EPS" --scheme mult --procs "$P" --out "$OUT/$name.json" "$@"
}
run test_1cam        --order 2 --only 21.png        # quick check first: "feasible poses max" must be <= 1
run colmap_order1    --order 1
run colmap_order2    --order 2                      # main baseline
run gt_order2        --order 2 --points gt          # SLUE in its own setting (true points)
echo "finished: $(date)"
