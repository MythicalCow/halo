#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="${1:?output directory}"
adapter="${2:?adapter path or Hub repo}"
python evaluate.py --out "$out/base"
python evaluate.py --adapter "$adapter" --out "$out/trained"
