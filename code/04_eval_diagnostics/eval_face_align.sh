#!/bin/bash
# A/B sweep of execution-layer facet-normal alignment (face-gain) on f5999.
set -u
CKPT=/data1/<USER>/ckpts_saved/ah_v1_5999
GPU=${GPU:-0}
PORT=${PORT:-8777}
EP=${EP:-16}

source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi
LOG=/dev/shm/fw/srv_face.log
rm -f "$LOG"

CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 \
  nohup .venv/bin/python -u /data1/<USER>/pi05_server.py \
  --dir "$CKPT" --port "$PORT" > "$LOG" 2>&1 &
SRV=$!
for i in $(seq 1 180); do
  grep -q LISTENING "$LOG" 2>/dev/null && break
  kill -0 $SRV 2>/dev/null || { echo "server died"; tail -25 "$LOG"; exit 1; }
  sleep 5
done
grep -q LISTENING "$LOG" || { echo "server timeout"; tail -35 "$LOG"; kill -9 $SRV; exit 1; }
echo "server ready $(date)"

COMMON="--port $PORT --episodes $EP --steps 110 --replan 5 \
  --lateral 0.8 --lat-freeze 0.28 --qdot-cap 3.4 --swing-gain 1.0"

for FG in 0.0 0.3 0.6 1.0; do
  TAG="face_${FG}"
  echo "=== rollout $TAG face_gain=$FG $(date) ==="
  python3 /data1/<USER>/launch_ah.py "$GPU" /data/<USER>/smallnet_v3 \
    /data1/<USER>/pi05_rollout_boost.py \
    $COMMON --face-gain "$FG" --face-cap 0.35 --tag "$TAG"
  echo "--- done $TAG rc=$? $(date) ---"
done
kill -9 $SRV 2>/dev/null
echo "=== all done $(date) ==="
