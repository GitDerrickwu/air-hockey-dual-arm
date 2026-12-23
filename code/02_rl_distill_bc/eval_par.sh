#!/bin/bash
# Parallel fixed-seed evaluation of eval_abs.py on the GPU box.
#   eval_par.sh <ckpt|fanbase> <n_total> <seed0> <out_json> [modes] [shards]
# Splits the seed range into shards, one process each, then merges per_seed.
# GPUS: space separated card list, default "0 1" (at most two cards are used).
set -eu
CK=${1:?ckpt|fanbase}; N=${2:?n}; S0=${3:?seed0}; OUT=${4:?out.json}
MODES=${5:-both}; SH=${6:-6}
GPUS=${GPUS:-0 1}
read -r -a CARD <<<"$GPUS"
NCARDS=${#CARD[@]}
HERE=/data1/<USER>/ah_gpu
PY=/data/<USER>/robotwin_env/envs/robotwin/bin/python
export AH_ROOT=$HERE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
TMP=$(mktemp -d "$HERE/.evp.XXXXXX")
per=$(( (N + SH - 1) / SH ))
pids=()
for i in $(seq 0 $((SH - 1))); do
  s0=$(( S0 + i * per ))
  n=$(( per ))
  if (( s0 + n > S0 + N )); then n=$(( S0 + N - s0 )); fi
  if (( n <= 0 )); then continue; fi
  CUDA_VISIBLE_DEVICES=${CARD[$(( i % NCARDS ))]} "$PY" -u "$HERE/eval_abs.py" "$CK" "$n" "$s0" "$TMP/r$i.json" "$MODES" \
      >"$TMP/r$i.log" 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
echo "shards failed: $fail"
"$PY" - "$TMP" "$OUT" "$CK" "$N" "$S0" <<'PY'
import glob, json, sys
tmp, out, ck, n, s0 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
merged = {"ckpt": ck, "n": n, "seed0": s0, "res": {}}
for f in sorted(glob.glob(tmp + "/r*.json")):
    d = json.load(open(f))
    for mode, r in d["res"].items():
        m = merged["res"].setdefault(mode, {"episodes": 0, "returns": 0.0, "right_returns": 0.0,
                                            "left_returns": 0.0, "goals_for": 0, "goals_against": 0,
                                            "ends": {}, "lost_right": 0, "lost_left": 0,
                                            "per_seed": [], "ik": {}})
        k = r["episodes"]
        for key in ("returns", "right_returns", "left_returns"):
            m[key] = m.get(key, 0.0) + r.get(key, 0.0) * k
        m["episodes"] += k
        for key in ("goals_for", "goals_against", "lost_right", "lost_left"):
            m[key] = m.get(key, 0) + r.get(key, 0)
        for e, c in (r.get("ends") or {}).items():
            m["ends"][e] = m["ends"].get(e, 0) + c
        m["per_seed"] += r.get("per_seed", [])
        for e, c in (r.get("ik") or {}).items():
            m["ik"][e] = m["ik"].get(e, 0) + c
for mode, m in merged["res"].items():
    k = max(1, m["episodes"])
    for key in ("returns", "right_returns", "left_returns"):
        m[key] = m.get(key, 0.0) / k
    ps = m["per_seed"]
    if len(ps) > 1:
        mean = sum(ps) / len(ps)
        m["se"] = (sum((x - mean) ** 2 for x in ps) / (len(ps) - 1) / len(ps)) ** 0.5
    m["median"] = sorted(ps)[len(ps) // 2] if ps else 0
json.dump(merged, open(out, "w"), indent=1)
for mode, m in merged["res"].items():
    print("EVAL %-8s n=%d returns %.3f (se %.3f) median %s goals %d-%d lost R %d L %d  %s" % (
        mode, m["episodes"], m["returns"], m.get("se", 0), m["median"],
        m["goals_for"], m["goals_against"], m["lost_right"], m["lost_left"],
        dict(sorted(m["ends"].items(), key=lambda kv: -kv[1]))))
print("MERGED", out)
PY
rm -rf "$TMP"
