#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e /tmp/pocket-output || { echo 'Use a fresh container for this run.'; exit 1; }
if [[ ! -f /tmp/pocket-data/train.jsonl ]]; then python pressure.py /tmp/pocket-data; fi
echo '40a5b01c68945544ef7c0b17f51b62a9e1438b822dc765e0ba9e93789ff0ae72  /tmp/pocket-data/train.jsonl' | sha256sum -c -
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root="$(cd ../.. && pwd)"
export PYTHONPATH="$root"
cd "$root"
python "$root/scripts/training/sft.py" "$root/competition/pocket/fit.yaml"
python - <<'PY'
from pathlib import Path
import json
p,=Path('/tmp/pocket-output').glob('checkpoint-*/trainer_state.json')
s=json.loads(p.read_text())
if s['global_step']!=s['max_steps'] or not (p.parent/'adapter_model.safetensors').exists():
    raise RuntimeError('Incomplete training run')
print('Finished',s['global_step'],'optimizer steps')
PY
