#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?output path}
for key in base parent online; do
    extra=()
    if [[ $key == parent ]]; then extra=(--adapter "$2"); fi
    if [[ $key == online ]]; then extra=(--adapter "$3"); fi
    python evaluate.py --unassisted --seed 634217 --seed 735029 --seed 846137 --batch 16 --out "$out/$key" "${extra[@]}"
done
