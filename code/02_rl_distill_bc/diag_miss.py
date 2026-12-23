"""Why does a rally end with missed_return?  Records, for the side that failed, where the
puck was heading and how close the mallet ever came.

python diag_miss.py <n> <seed0> <out_json>

Both arms play the hand-written controller through the same target path as the networks
(mode "fanbase"), so this is the teacher's own ceiling being measured.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("AH_ROOT", "/data/home/ah"))
from abs_ctl import HIT_Y, KIN_DIM, _fan, base_from_obs  # noqa: E402
from train_duel import limit_threads  # noqa: E402
from duel_gym_sp import DuelGymSP, TAGS  # noqa: E402

base = base_from_obs

n, seed0, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
limit_threads()
env = DuelGymSP(seed=seed0, obs_mode="kin", action_mode="absolute", ema_alpha=1.0, slew=0.0)

LO, HI = (float(v[0]) for v in _fan(np.array([HIT_Y])))
rec = []


def wrap(tag, f):
    def g(o):
        px, py = o[0] * 0.5, o[1] + 0.5
        vx, vy = o[2] * 2.0, o[3] * 2.0
        mx, my = o[5] * 0.29 + 0.01, o[6] * 0.1375 - 0.14
        rec.append((tag, py, vy, float(o[10]) > 0.5, float(o[13]) * 0.5, float(o[11]) * 2.0,
                    float(np.hypot(px - mx, py - my))))
        return f(o)

    return g


pol = {t: wrap(t, base) for t in TAGS}
rows = []
for k in range(n):
    rec.clear()
    env.reset(seed0 + k)
    info = None
    try:
        _, _, info = env.collect(pol, record=False)
    except Exception as exc:  # unstable spawn
        rows.append({"seed": seed0 + k, "error": repr(exc)[:120]})
        continue
    side = info.get("failed_side")
    r = {"seed": seed0 + k, "end": info.get("end"), "returns": info.get("returns"), "side": side}
    if info.get("end") == "missed_return" and side:
        w = [x for x in rec if x[0] == side]
        start = 0                                   # only the last approach counts
        for i in range(1, len(w)):
            if w[i][3] and not w[i - 1][3]:
                start = i
        seg = w[start:]
        appr = [x for x in seg if x[3] and x[5] > 0.05]      # approaching, still before the hit line
        if appr:
            over = [max(LO - x[4], x[4] - HI, 0.0) for x in appr]
            i = int(np.argmin(over))
            r.update({"bx": appr[i][4], "tau": appr[i][5], "over_best": over[i],
                      "reachable": over[i] <= 0.0, "reach_margin": float(min(appr[i][4] - LO, HI - appr[i][4]))})
            r["span"] = [float(min(x[4] for x in appr)), float(max(x[4] for x in appr))]
            r["tau_at_best"] = appr[i][5]
        if seg:
            r["min_dist"] = float(min(x[6] for x in seg))
            r["min_dist_last"] = float(min(x[6] for x in seg[-25:]))
            r["puck_py_at_closest"] = float(min(seg, key=lambda x: x[6])[1])
            r["n_actions_seg"] = len(seg)
    rows.append(r)

good = [r for r in rows if "error" not in r]
miss = [r for r in good if r["end"] == "missed_return"]
reach = [r for r in miss if r.get("reachable")]
unreach = [r for r in miss if r.get("reachable") is False]
summary = {
    "n": n, "seed0": seed0, "errors": len(rows) - len(good),
    "fan_at_hit_line": [LO, HI],
    "ends": {},
    "missed": len(miss),
    "missed_reachable": len(reach), "missed_unreachable": len(unreach),
    "missed_no_approach": sum(1 for r in miss if "bx" not in r),
    "reach_min_dist_median": float(np.median([r["min_dist"] for r in reach])) if reach else None,
    "reach_min_dist_p90": float(np.percentile([r["min_dist"] for r in reach], 90)) if reach else None,
    "reach_tau_median": float(np.median([r["tau"] for r in reach])) if reach else None,
    "unreach_margin_median": float(np.median([-r["reach_margin"] for r in unreach])) if unreach else None,
}
for r in good:
    summary["ends"][r["end"]] = summary["ends"].get(r["end"], 0) + 1
json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1)
print(json.dumps(summary, indent=1))
print("DIAG_DONE")
