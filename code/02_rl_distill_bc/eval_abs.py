"""Evaluate two networks (one per arm) that give the mallet target directly, on fixed seeds.

python eval_abs.py <ckpt|fanbase> <n> <seed0> <out_json> [modes]
modes, comma separated, out of both, right, left, fanbase (default both,right,left):
  both     each arm its own network
  right    the right arm's network against the hand-written controller on the left
  left     the left arm's network against the hand-written controller on the right
  fanbase  the hand-written controller on both arms, through the same target path as the networks
The hand-written controller in its original form is measured by eval_base.py on the same seeds.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("AH_ROOT", "/data/home/ah"))
from abs_ctl import KIN_DIM, base_from_obs  # noqa: E402
from duel_gym_sp import TAGS  # noqa: E402
from train_duel import err_info, limit_threads, make_actor, summarize  # noqa: E402

path, n, seed0, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
modes = (sys.argv[5] if len(sys.argv) > 5 else "both,right,left").split(",")
_ema_env = os.environ.get("AH_EMA")
ema_override = float(sys.argv[6]) if len(sys.argv) > 6 else (
    float(_ema_env) if _ema_env else None)
limit_threads()
ck = torch.load(path, map_location="cpu") if path != "fanbase" else None
a = (ck.get("args") or {}) if ck else {}
if ck and ck.get("teacher"):                      # the observation is defined in terms of HIT_Y
    import abs_ctl as _ac                     # so a silent mismatch would feed the net wrong inputs
    for _k, _v in ck["teacher"].items():
        if isinstance(_v, (int, float)) and isinstance(getattr(_ac, _k, None), (int, float)):
            if abs(getattr(_ac, _k) - _v) > 1e-9:
                raise SystemExit("teacher/observation mismatch on %s: running %r, trained with %r"
                                 % (_k, getattr(_ac, _k), _v))
from duel_gym_sp import DuelGymSP  # noqa: E402

env = DuelGymSP(seed=seed0, obs_mode="kin", action_mode="absolute",
                ema_alpha=ema_override if ema_override is not None else a.get("ema", 1.0),
                slew=a.get("slew", 0.0))
nets = {}
if ck:
    for tag in TAGS:
        hidden = ck["nets"][tag]["l1.weight"].shape[0]   # read the width off the weights
        nets[tag] = make_actor(KIN_DIM, hidden)
        nets[tag].load_state_dict(ck["nets"][tag])
        nets[tag].eval()


def det(tag):
    def f(o):
        with torch.no_grad():
            mu, _ = nets[tag](torch.tensor(o, dtype=torch.float32).reshape(1, -1))
        return torch.tanh(mu).squeeze(0).numpy()

    return f


def base(o):
    return base_from_obs(o)


res = {}
for mode in modes:
    pol = {"both": {t: det(t) for t in TAGS}, "right": {"right": det("right"), "left": base},
           "left": {"right": base, "left": det("left")},
           "fanbase": {"right": base, "left": base}}[mode]
    env.ik_stat = {k: 0 for k in env.ik_stat}
    rows = []
    for k in range(n):
        try:
            env.reset(seed0 + k)
            _, _, info = env.collect(pol, record=False)
        except Exception as exc:  # a few seeds are physically unstable at spawn
            info = err_info(exc)
        info["seed"] = seed0 + k
        rows.append(info)
    good = [r for r in rows if not r.get("error")]
    s = summarize(rows)
    ret = np.array([r["returns"] for r in good], dtype=float)
    s.update({"left_returns": float(np.mean([r["left_returns"] for r in good])) if good else 0.0,
              "se": float(ret.std(ddof=1) / np.sqrt(len(ret))) if len(ret) > 1 else 0.0,
              "lost_right": int(sum(1 for r in good if r.get("failed_side") == "right")),
              "lost_left": int(sum(1 for r in good if r.get("failed_side") == "left")),
              "per_seed": ret.astype(int).tolist(), "ik": {k: v for k, v in env.ik_stat.items()}})
    res[mode] = s
    print("EVAL %-8s returns %.3f (se %.3f) median %.0f  hits R %.2f L %.2f  lost R %d L %d  goals R %d L %d" % (
        mode, s["returns"], s["se"], float(np.median(ret)) if len(ret) else 0, s["right_returns"],
        s["left_returns"], s["lost_right"], s["lost_left"], s["goals_for"], s["goals_against"]), flush=True)
with open(out, "w") as f:
    json.dump({"ckpt": path, "step": ck.get("step") if ck else None, "seed0": seed0, "n": n, "res": res}, f)
print("EVAL_DONE", flush=True)
