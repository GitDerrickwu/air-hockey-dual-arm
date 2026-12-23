#!/bin/bash
# RL on the teacher's levers over the duel's rally length.
#   run_rl.sh [out_npz] [iters] [pop] [train_seeds] [procs]
set -eu
HERE=/data1/<USER>/ah_gpu
PY=/data/<USER>/robotwin_env/envs/robotwin/bin/python
OUT=${1:-$HERE/rl/run1.npz}
IT=${2:-24}
POP=${3:-16}
SEEDS=${4:-12}
PROCS=${5:-20}
export AH_ROOT=$HERE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# The sweep winner, so the search starts from the tuned controller (5.79 rallies per rally on
# 48 seeds); without these abs_ctl falls back to its older defaults and the start is 5.17.
export AH_HIT_Y=-0.24 AH_TAU_S=0.38 AH_CLIP_Y0=-0.34 AH_L_STROKE=0.15 \
       AH_RETURN_SPEED=0.72 AH_AIM_X=0.0
cd "$HERE"
mkdir -p "$(dirname "$OUT")"
# w-scale 0 keeps theta0 bit-identical to the hand-written teacher, so generation 0 is really
# the tuned controller and any gain afterwards is the search's.
CUDA_VISIBLE_DEVICES=0,1 nohup "$PY" -u rl_teacher.py --out "$OUT" --iters "$IT" --pop "$POP" \
  --train-seeds "$SEEDS" --val-seeds 24 --procs "$PROCS" --w-scale 0 \
  --sigma 0.20 --sigma-decay 1.0 --alpha 0.10 --check-every 3 --seed 1 --seed-stride 0 \
  > "${OUT%.npz}.log" 2>&1 &
echo "started pid $! -> ${OUT%.npz}.log"
