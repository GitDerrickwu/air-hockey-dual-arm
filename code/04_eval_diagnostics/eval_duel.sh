#!/bin/bash
# Duel: pi0.5 drives the near arm, duel_v8 drives the far arm, recorded.
# usage: eval_duel.sh <checkpoint_dir> <tag> [matches] [max_returns]
set -u
CKPT=${1:?checkpoint dir}
TAG=${2:?tag}
M=${3:-3}
R=${4:-20}
GPU=${GPU:-0}
PORT=${PORT:-8778}
PKG=/data/<USER>/robotwin_env/DuelFull/AUBO_i5H_AirHockey

source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi
LOG=/dev/shm/fw/srv_${TAG}.log
rm -f "$LOG"

echo "=== duel server $(date) ckpt=$CKPT gpu=$GPU ==="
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
echo "duel server ready"

echo "=== duel rollout $(date) pkg=$PKG ==="
AH_PKG="$PKG" python3 /data1/<USER>/launch_ah.py "$GPU" /data/<USER>/smallnet_v3 \
  /data1/<USER>/pi05_duel.py \
  --port "$PORT" --tag "$TAG" --matches "$M" --max-returns "$R" --video
RC=$?

kill -9 $SRV 2>/dev/null
echo "=== duel done rc=$RC $(date) ==="
exit $RC
