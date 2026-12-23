#!/bin/bash
# Single-arm eval for the final DAgger-v3 checkpoint (1999 steps).
# Runs off (no lateral assist) and frz (lateral 0.8 + freeze 0.28) with the
# same 16 seeds, sharing one policy server.
set -u
CKPT=${1:?checkpoint dir}
BASE=${2:?tag base}
EP=${3:-16}
STEPS=${4:-110}
REPLAN=${5:-5}
GPU=${GPU:-3}
PORT=${PORT:-8777}

source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi
LOG=/dev/shm/fw/srv_${BASE}.log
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

run_one () {
  local tag="$1"; shift
  echo "=== rollout $tag $(date) ==="
  python3 /data1/<USER>/launch_ah.py "$GPU" /data/<USER>/smallnet_v3 \
    /data1/<USER>/pi05_rollout_single.py \
    --port "$PORT" --tag "$tag" --episodes "$EP" --steps "$STEPS" --replan "$REPLAN" \
    "$@"
  echo "=== $tag done rc=$? $(date) ==="
}

run_one "${BASE}_off"
run_one "${BASE}_frz" --lateral 0.8 --lat-freeze 0.28

kill -9 $SRV 2>/dev/null
wait $SRV 2>/dev/null
echo "=== all done $(date) ==="
