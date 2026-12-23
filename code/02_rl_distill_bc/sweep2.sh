#!/bin/bash
# Second sweep: push the meeting depth to the edge of the measured fan and vary the aimed
# return speed around the best so far.  PAIRS holds "hit_y:return_speed" items.
set -eu
N=${1:-60}; S0=${2:-73000}; OUT=${3:-/data1/<USER>/ah_gpu/sweep2}; SH=${4:-6}
PAIRS=${PAIRS:-"-0.24:0.72 -0.27:0.72 -0.30:0.72 -0.27:0.90 -0.27:0.60"}
HERE=/data1/<USER>/ah_gpu
mkdir -p "$OUT"
for p in $PAIRS; do
  HIT=${p%%:*}; RS=${p##*:}
  CLIP=$(python3 -c "print(round($HIT-0.10,3))")
  tag="hit${HIT}_rs${RS}"
  AH_HIT_Y=$HIT AH_RETURN_SPEED=$RS AH_CLIP_Y0=$CLIP GPUS="0 1" \
    bash "$HERE/eval_par.sh" fanbase "$N" "$S0" "$OUT/$tag.json" fanbase "$SH" >"$OUT/$tag.log" 2>&1 || true
  printf '%-22s ' "$tag"
  grep '^EVAL' "$OUT/$tag.log" | sed 's/^EVAL fanbase *//' || echo FAILED
done
