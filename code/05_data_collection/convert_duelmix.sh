#!/bin/bash
# Wait for the 100-episode duel collection, then convert+append into lerobot_hockey.
set -u
source /data1/<USER>/fw_env.sh
SRC=/dev/shm/fw/duel_expert_100
DS=/data1/<USER>/lerobot_hockey
LOG=/dev/shm/fw/convert_duelmix.log

echo "=== waiting for collection $(date) ==="
while true; do
  N=$(ls $SRC/seed_*.npz 2>/dev/null | wc -l)
  if [ -f "$SRC/summary.json" ] && [ "$N" -ge 95 ]; then
    echo "collection done: $N npz $(date)"
    break
  fi
  sleep 20
done

# Backup dataset meta before appending (read-only /data1 is writable outside bwrap)
echo "=== backup meta $(date) ==="
cp -r "$DS/meta" /data1/<USER>/lerobot_hockey_meta_bak_duelmix 2>/dev/null || echo "backup failed (non-fatal)"

echo "=== baseline ==="
cat "$DS/meta/info.json" | python3 -c "import json,sys; d=json.load(sys.stdin); print('before: episodes',d.get('total_episodes'),'frames',d.get('total_frames'))"

echo "=== convert + append $(date) ==="
python3 /data1/<USER>/dagger_to_lerobot.py \
  --src "$SRC" --dataset "$DS" --start-episode 1391 \
  --tag-filter -1 --min-frames 20
RC=$?

echo "=== after ==="
cat "$DS/meta/info.json" | python3 -c "import json,sys; d=json.load(sys.stdin); print('after: episodes',d.get('total_episodes'),'frames',d.get('total_frames'))"
echo "=== convert done rc=$RC $(date) ==="
exit $RC
