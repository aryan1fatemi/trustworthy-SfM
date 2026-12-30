#!/usr/bin/env bash
# Domain shrinking (Ariyan's drip_lp.py) on LEGO spiral 30: start from a wide rotation / depth range and cut what the
# windows rule out. Same two starts and settings as Ariyan's chair job (drip_package/run_drip30.sh).
#     DRIP=/path/to/drip_package PY=/path/to/python bash run_drip_lego_spiral30.sh
# Results: out_lego_spiral30/drip/*.json. Finished runs are skipped.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DRIP=${DRIP:-$HOME/Downloads/drip_package}
PY=${PY:-python3}
P=${P:-11}
SCENE="$HERE/lego_spiral30"
OUT="$HERE/out_lego_spiral30/drip"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT"

run () {                # name, starting rotation bound (deg), starting depth range low, high (x COLMAP's depth)
    if [ -s "$OUT/$1.json" ] && grep -q '"touch"' "$OUT/$1.json"; then echo "== $1: done already"; return; fi
    echo "== $1   $(date)"
    "$PY" -u "$DRIP/drip_lp.py" --scene "$SCENE" --model "$SCENE/COLMAP results fixedK" --scheme mult --eps 3 --min-views 3 \
        --rot-start "$2" --depth-lo "$3" --depth-hi "$4" --rounds 8 --tol 0.01 --procs "$P" --out "$OUT/$1.json"
}
run start2_depth50    2  0.5 1.5
run start10_depth10x  10 0.1 10
echo "finished: $(date)"
