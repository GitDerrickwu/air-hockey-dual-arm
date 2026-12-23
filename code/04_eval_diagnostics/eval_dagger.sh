#!/bin/bash
# Collect DAgger (student rollout + v8 expert takeover) data with pi0.5.
# usage: eval_dagger.sh <checkpoint_dir> <tag> [seeds] [steps] [handover] [replan]
set -u
CKPT=${1:?checkpoint dir}
TAG=${2:?tag}
SEEDS=${3:-60000,60001,60002}
STEPS=${4:-110}
HANDOVER=${5:-0.55}
REPLAN=${6:-5}
GPU=${GPU:-0}
PORT=${PORT:-8777}
SAVE=${SAVE:-1}

source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi
LOG=/dev/shm/fw/srv_d_${TAG}.log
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

echo "=== dagger collect $(date) ==="
EXTRA=""
if [ "$SAVE" = "1" ]; then EXTRA="--save-frames"; fi
python3 /data1/<USER>/launch_ah.py "$GPU" /data/<USER>/smallnet_v3 \
  /data1/<USER>/dagger_collect.py \
  --port "$PORT" --tag "$TAG" --seeds "$SEEDS" --steps "$STEPS" \
  --handover "$HANDOVER" --replan "$REPLAN" $EXTRA
RC=$?
kill -9 $SRV 2>/dev/null
wait $SRV 2>/dev/null
echo "=== dagger done rc=$RC $(date) ==="
exit $RC
