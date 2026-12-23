#!/bin/bash
# Duel-mix fine-tune: single-arm + 100 duel-expert episodes, hot-start from 5999.
set -e
source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi

export CUDA_VISIBLE_DEVICES=3,4
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92

EXP=${1:-ah_duelmix}
shift || true

echo "=== duelmix train $(date) exp=$EXP gpus=$CUDA_VISIBLE_DEVICES ==="
exec .venv/bin/python -u scripts/train.py pi05_airhockey_duelmix \
  --exp-name="$EXP" --overwrite "$@"
