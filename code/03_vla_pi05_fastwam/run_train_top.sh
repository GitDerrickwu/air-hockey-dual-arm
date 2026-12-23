#!/bin/bash
# Train pi0.5 on the bird's-eye duel dataset, starting FROM the pi0.5 base
# checkpoint (no 5999 weights anywhere in the path).
set -e
source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi

# GPU3/4 are occupied by a long-standing vLLM service (39GB each, 0% util);
# use the completely free GPU0+1 instead.
export CUDA_VISIBLE_DEVICES=0,1
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92
# the root partition filled up once and killed a run; keep JAX scratch on shm
export TMPDIR=/dev/shm/jax_tmp
# OPENPI_DATA_HOME is set by fw_env.sh to /data1/<USER>/openpi_data,
# which contains the cached paligemma_tokenizer.model.  Do NOT point it at
# shm: an empty cache makes the tokenizer try gs://big_vision (no internet).
mkdir -p "$TMPDIR"

EXP=${1:-ah_top}
shift || true

echo "=== top train $(date) exp=$EXP gpus=$CUDA_VISIBLE_DEVICES ==="
exec .venv/bin/python -u scripts/train.py pi05_airhockey_top \
  --exp-name="$EXP" --overwrite "$@"
