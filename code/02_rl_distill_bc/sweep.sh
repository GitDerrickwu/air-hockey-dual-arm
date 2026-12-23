#!/bin/bash
# Sweep the meeting depth and the aimed return speed of the hand-written controller.
#   sweep.sh <n_serves> <seed0> <outdir> [shards]
# Prints one line per configuration; every configuration is evaluated on the same seeds.
set -eu
N=${1:-60}; S0=${2:-73000}; OUT=${3:-/data1/<USER>/ah_gpu/sweep1}; SH=${4:-6}
HERE=/data1/<USER>/ah_gpu
mkdir -p "$OUT"
for HIT in -0.075 -0.16 -0.24; do
  for RS in 0.72 0.50; do
    CLIP=$(python3 -c "print(round($HIT-0.10,3))")
    tag="hit${HIT}_rs${RS}"
    AH_HIT_Y=$HIT AH_RETURN_SPEED=$RS AH_CLIP_Y0=$CLIP GPUS="0 1" \
      bash "$HERE/eval_par.sh" fanbase "$N" "$S0" "$OUT/$tag.json" fanbase "$SH" >"$OUT/$tag.log" 2>&1 || true
    printf '%-22s ' "$tag"
    grep '^EVAL' "$OUT/$tag.log" | sed 's/^EVAL fanbase *//' || echo 'FAILED'
  done
done
