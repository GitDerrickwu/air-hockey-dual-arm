#!/bin/bash
# Train pi0.5 on the air hockey dataset with exactly 2 GPUs (3 and 4).
set -e
source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi

export CUDA_VISIBLE_DEVICES=3,4
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92

EXP=${1:-ah_1209}
shift || true

echo "=== start $(date) exp=$EXP gpus=$CUDA_VISIBLE_DEVICES ==="
exec .venv/bin/python -u scripts/train.py pi05_airhockey_lora \
  --exp-name="$EXP" --overwrite "$@"
