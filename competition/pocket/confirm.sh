#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../.. && pwd)"
for key in base selected; do
    extra=()
    if [[ $key == selected ]]; then extra=(--adapter "$2"); fi
    python evaluate.py --unassisted --seed 1900813 --seed 1902079 --seed 1903519 --batch 8 --families 48 --out "$1/$key" "${extra[@]}"
done
