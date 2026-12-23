#!/bin/bash
# A/B sweep of execution-layer swing-amplitude gain on the f5999 baseline.
# One policy server, multiple rollout configs, all with lateral frz compensation.
set -u
CKPT=/data1/<USER>/ckpts_saved/ah_v1_5999
GPU=${GPU:-0}
PORT=${PORT:-8777}
EP=${EP:-16}
STEPS=${STEPS:-110}
REPLAN=${REPLAN:-5}

source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi
LOG=/dev/shm/fw/srv_swing.log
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

COMMON="--port $PORT --episodes $EP --steps $STEPS --replan $REPLAN \
  --lateral 0.8 --lat-freeze 0.28 --qdot-cap 3.8"

for G in 1.0 1.4 1.8 2.2; do
  TAG="swing_g${G}"
  echo "=== rollout $TAG gain=$G $(date) ==="
  python3 /data1/<USER>/launch_ah.py "$GPU" /data/<USER>/smallnet_v3 \
    /data1/<USER>/pi05_rollout_boost.py \
    $COMMON --swing-gain "$G" --swing-ttc 0.30 --tag "$TAG"
  echo "--- done $TAG rc=$? $(date) ---"
done

kill -9 $SRV 2>/dev/null
echo "=== all done $(date) ==="
