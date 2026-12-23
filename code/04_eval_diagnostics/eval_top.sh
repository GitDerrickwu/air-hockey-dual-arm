#!/bin/bash
# Evaluate ONE checkpoint of the bird's-eye policy on 16 fixed seeds.
# GPU split: policy server on 5, sapien rollout on 2 (0 is training, 3/4 vLLM).
# usage: eval_top.sh <ckpt_dir> <tag> [episodes] [steps] [replan]
set -u
CKPT=${1:?checkpoint dir}
TAG=${2:?tag}
EP=${3:-16}
STEPS=${4:-110}
REPLAN=${5:-5}
SRV_GPU=${SRV_GPU:-5}
SIM_GPU=${SIM_GPU:-2}
PORT=${PORT:-8790}

source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi
LOG=/dev/shm/fw/srv_${TAG}.log
rm -f "$LOG"

echo "=== server $(date) ckpt=$CKPT config=pi05_airhockey_top gpu=$SRV_GPU ==="
CUDA_VISIBLE_DEVICES=$SRV_GPU XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 \
  nohup .venv/bin/python -u /data1/<USER>/pi05_server.py \
  --config pi05_airhockey_top --dir "$CKPT" --port "$PORT" > "$LOG" 2>&1 &
SRV=$!

for i in $(seq 1 240); do
  if grep -q LISTENING "$LOG" 2>/dev/null; then break; fi
  if ! kill -0 $SRV 2>/dev/null; then echo "server died"; tail -25 "$LOG"; exit 1; fi
  sleep 5
done
if ! grep -q LISTENING "$LOG" 2>/dev/null; then
  echo "server timeout"; tail -30 "$LOG"; kill -9 $SRV 2>/dev/null; exit 1
fi
echo "server ready"

echo "=== rollout $(date) ==="
python3 /data1/<USER>/launch_ah.py "$SIM_GPU" /data/<USER>/smallnet_v3 \
  /data1/<USER>/pi05_rollout_single.py \
  --port "$PORT" --tag "$TAG" --seed 60000 --episodes "$EP" \
  --steps "$STEPS" --replan "$REPLAN"
RC=$?

kill -9 $SRV 2>/dev/null
echo "=== eval done rc=$RC $(date) ==="
exit $RC
