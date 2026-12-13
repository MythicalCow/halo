#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${1:?output directory}"
adapter="${2:?first experiment adapter path or Hub repo}"
for side in base trained; do
    extra=()
    if [[ $side == trained ]]; then extra=(--adapter "$adapter"); fi
    python evaluate.py --original --families 12 --out "$out/evaluation/$side" "${extra[@]}"
    python evaluate.py --original --seed 78233 --seed 96739 --seed 116531 --families 40 --out "$out/replication/$side" "${extra[@]}"
done
