"""Measure a learned lever policy on fixed seeds (same bookkeeping as eval_abs.py).

  python rl_eval.py <rl_teacher.npz> <n> <seed0> <out.json> [procs] [theta|best]
"""
import json
import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("AH_ROOT", HERE))
import lever_policy_lin as lp  # noqa: E402

ENV = None


def _init(kw):
    global ENV
    from duel_gym_sp import DuelGymSP
    ENV = DuelGymSP(**kw)


def _run(task):
    theta, seed = task
    try:
        ENV.reset(int(seed))
        _, _, info = ENV.collect(lp.make_policy(theta), record=False)
        return int(seed), info, ""
    except Exception as exc:
        return int(seed), None, str(exc)[:80]


def main():
    npz, n, s0, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    procs = int(sys.argv[5]) if len(sys.argv) > 5 else 24
    key = sys.argv[6] if len(sys.argv) > 6 else "best"
    theta = np.load(npz)[key]
    kw = dict(seed=0, obs_mode="kin", action_mode="absolute", ema_alpha=1.0, slew=0.0,
              max_returns=25, max_actions_total=4000)
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    rows = []
    with ctx.Pool(procs, initializer=_init, initargs=(kw,)) as pool:
        for seed, info, err in pool.imap_unordered(_run, [(theta, s0 + i) for i in range(n)], chunksize=1):
            rows.append({"seed": seed, "info": info, "error": err})
    good = [r for r in rows if r["info"]]
    ret = np.array([r["info"]["returns"] for r in good], dtype=float)
    ends = {}
    for r in good:
        e = r["info"].get("end") or "?"
        ends[e] = ends.get(e, 0) + 1
    res = {"npz": npz, "key": key, "n": n, "seed0": s0, "episodes": len(good),
           "mean": float(ret.mean()), "median": float(np.median(ret)) if len(ret) else 0.0,
           "se": float(ret.std(ddof=1) / np.sqrt(len(ret))) if len(ret) > 1 else 0.0,
           "ge6": int((ret >= 6).sum()), "le2": int((ret <= 2).sum()),
           "max": int(ret.max()) if len(ret) else 0, "ends": ends,
           "per_seed": ret.astype(int).tolist(),
           "errors": [r["error"] for r in rows if r["error"]]}
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("RL_EVAL n=%d mean %.3f (se %.3f) median %.1f  ge6 %d  le2 %d  max %d  %s" % (
        res["episodes"], res["mean"], res["se"], res["median"], res["ge6"], res["le2"], res["max"], ends),
        flush=True)


if __name__ == "__main__":
    main()
