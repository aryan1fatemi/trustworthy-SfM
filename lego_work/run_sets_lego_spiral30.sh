#!/bin/bash
# Camera-centre and 500-point sets for lego_spiral30, same settings as Ariyan's chair_spiral30
# (joint_sets/run_rotation30.sh + run_points_pose30.sh), run locally instead of on HiPerGator.
#     bash run_sets_lego_spiral30.sh
#   1. known_rotation.py        rotations fixed at COLMAP's: centre boxes + boxes of 500 random points (seed 0)
#   2. rotation_bounds.py       per-camera rotation boxes, starting from +-2 deg
#   3. known_rotation.py --rot  the same 500 points with rotations unknown inside those boxes
# The range LPs are solved by fast_ranges.py (same LPs, structured interior point, ~20x faster than HiGHS here) into
# known_rotation.py's checkpoint; known_rotation.py then solves whatever is missing with HiGHS and writes its json.
# Uses js_local/ (registration_order patched for COLMAP 3.11.1 logs). Checkpointed: rerunning skips finished LPs.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${PY:-/usr/local/bin/python3}
P=${P:-12}
DATA="$HERE/lego_spiral30"
MODEL="$DATA/COLMAP results fixedK"
OUT="$HERE/out_lego_spiral30"
NCAMS=30; SCHEME=mult; EPS=3; RHO0=2.0; ROUNDS=3; NPOINTS=${NPOINTS:-500}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p "$OUT/fixedR" "$OUT/rot"
cd "$HERE/js_local"
echo "=== 1. rotations fixed at COLMAP's ($(date)) ==="
"$PY" -u "$HERE/fast_ranges.py" --out "$OUT/fixedR" --points $NPOINTS --joint ${JOINT-60} --procs $P
"$PY" -u known_rotation.py --scene "$DATA" --model "$MODEL" --n-cams $NCAMS --scheme $SCHEME --eps $EPS \
    --solver highs-ipm --procs $P --lp-time-limit 1800 --point-ranges $NPOINTS --point-seed 0 --out "$OUT/fixedR"
CENTRES=$(ls "$OUT"/fixedR/*_known_rotation_${NCAMS}cams.json)
echo "=== 2. rotation bounds, rho0 = $RHO0 deg ($(date)) ==="
"$PY" -u rotation_bounds.py --scene "$DATA" --model "$MODEL" --centres "$CENTRES" --n-cams $NCAMS \
    --scheme $SCHEME --eps $EPS --rho0 $RHO0 --rounds $ROUNDS --procs $P --out "$OUT/rot"
ROT=$(ls "$OUT"/rot/*_rotation_bounds.json)
echo "=== 3. rotations unknown inside the boxes ($(date)) ==="
"$PY" -u "$HERE/fast_ranges.py" --out "$OUT/rot" --rot "$ROT" --points $NPOINTS --procs $P
"$PY" -u known_rotation.py --scene "$DATA" --model "$MODEL" --n-cams $NCAMS --scheme $SCHEME --eps $EPS \
    --solver highs-ipm --procs $P --lp-time-limit 1800 --rot "$ROT" --rot-ranges \
    --point-ranges $NPOINTS --point-seed 0 --out "$OUT/rot"
echo "finished: $(date)"
