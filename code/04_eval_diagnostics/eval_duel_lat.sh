#!/bin/bash
# Duel: pi0.5 near arm WITH lateral compensation vs v8/MPC far arm, recorded.
# usage: eval_duel_lat.sh <checkpoint_dir> <tag> [matches] [max_returns] [lateral]
set -u
CKPT=${1:?checkpoint dir}
TAG=${2:?tag}
M=${3:-2}
R=${4:-20}
LAT=${5:-0.8}
GPU=${GPU:-0}
PORT=${PORT:-8778}
PKG=/data/<USER>/robotwin_env/DuelFull/AUBO_i5H_AirHockey

source /data1/<USER>/fw_env.sh
cd /data1/<USER>/openpi
LOG=/dev/shm/fw/srv_${TAG}.log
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
echo "duel-lat server ready $(date)"

echo "=== duel-lat rollout $(date) lateral=$LAT ==="
AH_PKG="$PKG" python3 /data1/<USER>/launch_ah.py "$GPU" /data/<USER>/smallnet_v3 \
  /data1/<USER>/pi05_duel_lat.py \
  --port "$PORT" --tag "$TAG" --matches "$M" --max-returns "$R" \
  --lateral "$LAT" --lat-cap 0.05 --lat-freeze 0.28 --video
RC=$?
kill -9 $SRV 2>/dev/null
echo "=== duel-lat done rc=$RC $(date) ==="
exit $RC
