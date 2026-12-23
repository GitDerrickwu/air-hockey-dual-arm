#!/bin/bash
# Chain: every 1000 steps, wait for the checkpoint, test the near arm, then duel.
# Both stages record video and drop json under /dev/shm/fw/.
# usage: nohup bash pi05_chain.sh > /dev/shm/fw/chain.log 2>&1 &
set -u
ROOT=${ROOT:-/data1/<USER>/openpi_ckpts/pi05_airhockey_lora/ah_v1}
STEPS=${STEPS:-1000 2000 3000 4000 5000 6000}
EP=${EP:-8}
DUELS=${DUELS:-3}
RETURNS=${RETURNS:-20}

mkdir -p /dev/shm/fw

for S in $STEPS; do
  D=$ROOT/$S
  while :; do
    if [ -f "$D/_CHECKPOINT_METADATA" ]; then
      a=$(du -sm "$D" 2>/dev/null | cut -f1)
      sleep 25
      b=$(du -sm "$D" 2>/dev/null | cut -f1)
      if [ -n "${a:-}" ] && [ "$a" = "${b:-x}" ] && [ "${a:-0}" -gt 500 ]; then
        break
      fi
    fi
    if ! ps -eo args | grep -q "[s]cripts/train.py"; then
      echo "[$(date)] training exited before step $S could be verified"; exit 1
    fi
    sleep 60
  done

  echo "[$(date)] ===== step $S ready (${b} MB) : single arm ====="
  bash /data1/<USER>/eval_pi05.sh "$D" s$S "$EP" 110 5
  echo "[$(date)] ===== step $S : duel vs v8 expert ====="
  bash /data1/<USER>/eval_duel.sh "$D" d$S "$DUELS" "$RETURNS"
done

echo "CHAIN_DONE $(date)"
