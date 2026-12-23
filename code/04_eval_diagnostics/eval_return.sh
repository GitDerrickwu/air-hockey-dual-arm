#!/bin/bash
# Ball-machine return-rate evaluation for one pi0.5 checkpoint.
# usage: eval_return.sh <ckpt_dir> <tag> <trials> [qdot_cap] [lateral]
set -u
CKPT=${1:?ckpt dir}
TAG=${2:?tag}
TRIALS=${3:-12}
CAP=${4:-3.4}
LAT=${5:-0.8}
SERVE=${6:-machine}
GPU=${GPU:-0}
PORT=${PORT:-8781}

source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi
LOG=/dev/shm/fw/srv_ret_${TAG}.log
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

echo "=== return eval $(date) ==="
python3 /data1/<USER>/launch_ah.py "$GPU" /data/<USER>/smallnet_v3 \
  /data1/<USER>/eval_return.py \
  --port "$PORT" --tag "$TAG" --trials "$TRIALS" --qdot-cap "$CAP" --lateral "$LAT" \
  --out /dev/shm/fw/ret_${TAG} --serve "$SERVE"
RC=$?

kill -9 $SRV 2>/dev/null
echo "=== return eval done rc=$RC $(date) ==="
exit $RC
