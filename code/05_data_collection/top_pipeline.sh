#!/bin/bash
# Watch the top-view collection, then: convert -> norm stats -> train from base.
set -x
SRC=/dev/shm/fw/top_200
LOG=/dev/shm/fw/top_pipeline.log

# 1) wait for the batch collector to finish (process gone AND no new npz for 3 checks)
stable=0
while true; do
  if ! pgrep -f "duel_collect_top.py" > /dev/null; then
    stable=$((stable+1))
  else
    stable=0
  fi
  if [ "$stable" -ge 3 ]; then break; fi
  sleep 60
done
echo "$(date) collection done: $(ls $SRC/*.npz | wc -l) episodes" >> $LOG

# 2) convert everything into the fresh dataset
source /data1/<USER>/fw_env.sh
/data1/<USER>/openpi/.venv/bin/python /data1/<USER>/top_to_lerobot.py \
  --src $SRC --dataset /data1/<USER>/lerobot_top >> $LOG 2>&1 || exit 1

# 3) recompute norm stats over the full dataset
cd /data1/<USER>/openpi
.venv/bin/python scripts/compute_norm_stats.py --config-name pi05_airhockey_top >> $LOG 2>&1 || exit 1

# 4) launch training FROM the pi0.5 base checkpoint (GPU 3,4)
nohup bash /data1/<USER>/run_train_top.sh ah_top > /dev/shm/fw/train_top.log 2>&1 &
echo "$(date) training launched" >> $LOG
