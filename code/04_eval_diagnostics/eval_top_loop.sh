#!/bin/bash
# Evaluate every 500 training steps as soon as the checkpoint is complete.
# Writes one line per checkpoint to /dev/shm/fw/eval_top/summary.txt.
set -u
CK=/data1/<USER>/openpi_ckpts/pi05_airhockey_top/ah_top
OUT=/dev/shm/fw/eval_top
mkdir -p "$OUT"
PY=/data1/<USER>/openpi/.venv/bin/python

echo "=== eval loop start $(date) ===" >> "$OUT/loop.log"

for step in 500 1000 1500 2000 2500; do
  D=$CK/$step
  while true; do
    if [ -d "$D/params" ]; then
      # let the async checkpoint write settle before reading it
      n1=$(ls "$D/params" 2>/dev/null | wc -l)
      sleep 15
      n2=$(ls "$D/params" 2>/dev/null | wc -l)
      [ "$n1" = "$n2" ] && [ "$n2" -gt 0 ] && break
    fi
    if ! pgrep -f "scripts/train.py" > /dev/null; then
      echo "=== $(date) training gone, step $step never landed ===" >> "$OUT/loop.log"
      exit 0
    fi
    sleep 60
  done
  echo "=== $(date) evaluating step $step ===" >> "$OUT/loop.log"
  bash /data1/<USER>/eval_top.sh "$D" "s$step" 16 110 5 > "$OUT/log_$step.txt" 2>&1
  "$PY" /data1/<USER>/eval_summary.py /dev/shm/fw/rollout/"s$step" "$step" | tee -a "$OUT/summary.txt"
done
echo "=== eval loop done $(date) ===" >> "$OUT/loop.log"
