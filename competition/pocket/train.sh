#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
test ! -e /tmp/pocket-output || { echo 'Use a fresh container for this run.'; exit 1; }
echo 'ec9b4cbf98cb449d1d81e5f5b76d0990293479d050522fe296cec53b4f8e0607  /tmp/pocket-data/train.jsonl' | sha256sum -c -
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
root="$(cd ../.. && pwd)"
export PYTHONPATH="$root"
python "$root/scripts/training/sft.py" "$PWD/gemma.yaml"
python - <<'PY'
from pathlib import Path
import json
p,=Path('/tmp/pocket-output').glob('checkpoint-*/trainer_state.json')
s=json.loads(p.read_text())
if s['global_step']!=s['max_steps'] or not (p.parent/'adapter_model.safetensors').exists():
    raise RuntimeError('Incomplete training run')
print('Finished',s['global_step'],'optimizer steps')
PY
