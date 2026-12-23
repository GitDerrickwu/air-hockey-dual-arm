#!/bin/bash
# Collect top-down duel demonstrations in batches, each in its own process with
# a timeout so one wedged seed cannot stall the whole run (the rink has a few
# percent of seeds where planning stalls forever).
set -u
OUT=${OUT:-/dev/shm/fw/top_200}
START=${START:-76100}
BATCH=${BATCH:-40}
NBATCH=${NBATCH:-5}
MAXRET=${MAXRET:-10}
PER_BATCH_TIMEOUT=${PER_BATCH_TIMEOUT:-1800}

mkdir -p "$OUT"
for i in $(seq 0 $((NBATCH - 1))); do
  s0=$((START + i * BATCH))
  s1=$((s0 + BATCH - 1))
  seeds=$(python3 -c "print(','.join(str(x) for x in range($s0, $s1 + 1)))")
  echo "=== batch $i: seeds $s0..$s1  $(date) ==="
  AH_PKG=/data/<USER>/robotwin_env/DuelFull/AUBO_i5H_AirHockey \
  timeout "$PER_BATCH_TIMEOUT" python3 /data1/<USER>/launch_ah.py 0 \
    /data/<USER>/robotwin_env/DuelFull/AUBO_i5H_AirHockey \
    /data1/<USER>/duel_collect_top.py \
    --seeds "$seeds" --out "$OUT" --max-returns "$MAXRET" --save-frames
  echo "=== batch $i rc=$?  npz=$(ls "$OUT"/*.npz 2>/dev/null | wc -l) ==="
done
echo "TOP_COLLECT_DONE $(ls "$OUT"/*.npz 2>/dev/null | wc -l) episodes"
