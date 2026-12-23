#!/bin/bash
# Evaluate one pi0.5 checkpoint on a single arm.
# The policy server (JAX) and the sapien rollout share one free GPU: training
# owns 3+4 for the whole run, so evaluation must not touch them.
# usage: eval_pi05.sh <checkpoint_dir> <tag> [episodes] [steps] [replan]
set -u
CKPT=${1:?checkpoint dir}
TAG=${2:?tag}
EP=${3:-8}
STEPS=${4:-110}
REPLAN=${5:-5}
GPU=${GPU:-0}
PORT=${PORT:-8777}
EXTRA=${EXTRA:-}

source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi
LOG=/dev/shm/fw/srv_${TAG}.log
rm -f "$LOG"

echo "=== server $(date) ckpt=$CKPT gpu=$GPU ==="
CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 \
  nohup .venv/bin/python -u /data1/<USER>/pi05_server.py \
  --dir "$CKPT" --port "$PORT" > "$LOG" 2>&1 &
SRV=$!

for i in $(seq 1 180); do
  if grep -q LISTENING "$LOG" 2>/dev/null; then break; fi
  if ! kill -0 $SRV 2>/dev/null; then echo "server died"; tail -25 "$LOG"; exit 1; fi
  sleep 5
done
grep -q LISTENING "$LOG" || { echo "server timeout"; tail -35 "$LOG"; kill -9 $SRV; exit 1; }
echo "server ready"

echo "=== rollout $(date) ==="
python3 /data1/<USER>/launch_ah.py "$GPU" /data/<USER>/smallnet_v3 \
  /data1/<USER>/pi05_rollout_single.py \
  --port "$PORT" --tag "$TAG" --episodes "$EP" --steps "$STEPS" --replan "$REPLAN" --video $EXTRA
RC=$?

kill -9 $SRV 2>/dev/null
echo "=== single-arm done rc=$RC $(date) ==="
exit $RC
