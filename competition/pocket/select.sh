#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for key in incumbent candidate; do
    repo="$2"
    if [[ $key == candidate ]]; then repo="$3"; fi
    python evaluate.py --unassisted --seed 1009003 --seed 1009837 --seed 1011149 --batch 32 --families 24 --adapter "$repo" --out "$1/$key"
done
