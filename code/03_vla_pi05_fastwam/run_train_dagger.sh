#!/bin/bash
# DAgger fine-tune: hot-start from ah_v1 5000 and train on expert-correction episodes.
set -e
source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi

export CUDA_VISIBLE_DEVICES=3,4
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92

EXP=${1:-ah_dagger}
shift || true

echo "=== dagger train $(date) exp=$EXP gpus=$CUDA_VISIBLE_DEVICES ==="
exec .venv/bin/python -u scripts/train.py pi05_airhockey_dagger \
  --exp-name="$EXP" --overwrite "$@"
