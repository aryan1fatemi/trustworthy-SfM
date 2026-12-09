#!/bin/bash
# RAIM baseline on both 30-view spirals (about 2 minutes on a laptop).   PY=<python> bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"; PY=${PY:-python3}; mkdir -p results
LEGO=../lego_work/lego_spiral30; LM="$LEGO/COLMAP results fixedK"
CHAIR=../chair/chair_spiral30;   CM="$CHAIR/COLMAP results exhaustive"
run () { # scene name, scene, model, setting name, I_REQ, C_REQ, P_KP
    for mode in pnp joint; do "$PY" -W ignore raim.py --scene "$2" --model "$3" --mode $mode --i-req $5 --c-req $6 --p-kp $7 --out results/$1_${mode}_$4.json; done; }
for s in "lego|$LEGO|$LM" "chair|$CHAIR|$CM"; do IFS='|' read -r n d m <<< "$s"
    run $n "$d" "$m" paper   1e-5 1e-5 1e-4       # the paper's numbers
    run $n "$d" "$m" relaxed 1e-3 1e-3 1e-6       # main run: relaxed risk, optimistic failure rate
    run $n "$d" "$m" strict  1e-5 1e-5 1e-7
done
