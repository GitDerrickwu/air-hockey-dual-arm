#!/bin/bash
# Collect duel-expert episodes seed-by-seed with a per-seed timeout, so a
# stuck IK seed cannot hang the whole batch. Skips seeds already collected.
set -u
source /data1/<USER>/fw_env.sh
OUT=/dev/shm/fw/duel_expert_100
LOG=/dev/shm/fw/duel_collect_batched.log
PY=/data/<USER>/robotwin_env/envs/robotwin/bin/python
SCRIPT=/data1/<USER>/duel_collect_expert.py

GAP=${GAP:-1}
TMO=${TMO:-45}

echo "=== batched collect start $(date) ==="
ok=0; skip=0; fail=0
for i in $(seq 0 99); do
  s=$((72000 + i))
  if [ -f "$OUT/seed_${s}.npz" ]; then
    skip=$((skip+1)); continue
  fi
  timeout "${TMO}s" env AH_PKG=/data/<USER>/robotwin_env/DuelFull/AUBO_i5H_AirHockey \
    python3 /data1/<USER>/launch_ah.py 0 /data/<USER>/smallnet_v3 \
    "$SCRIPT" --seeds "$s" --out "$OUT" --max-returns 10 --save-frames \
    >> "$LOG" 2>&1
  rc=$?
  if [ -f "$OUT/seed_${s}.npz" ]; then
    ok=$((ok+1))
  else
    fail=$((fail+1))
    echo "TIMEOUT/FAIL seed $s rc=$rc $(date)" >> "$LOG"
  fi
done
echo "=== batched collect done $(date): ok=$ok skip=$skip fail=$fail ==="
# summary from collected npz
$PY - <<'PYEOF'
import glob, json
from pathlib import Path
out = Path("/dev/shm/fw/duel_expert_100")
rows = []
for f in sorted(out.glob("seed_*.npz")):
    try:
        import numpy as np
        d = np.load(f)
        rows.append({"seed": int(d["seed"]), "frames": int(len(d["state"]))})
    except Exception:
        pass
(out / "summary.json").write_text(json.dumps(rows, indent=1))
print("summary written for", len(rows), "episodes", "total frames", sum(r["frames"] for r in rows))
PYEOF
