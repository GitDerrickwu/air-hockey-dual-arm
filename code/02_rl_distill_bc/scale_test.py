"""Find where parallel rollouts stop scaling: run K rallies per worker and report wall time.

  python scale_test.py <K> <N1,N2,...>
"""
import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import multiprocessing as mp
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("AH_ROOT", HERE)
import lever_policy as lp  # noqa: E402

THETA = None


def _work(args):
    k, seed0 = args
    from duel_gym_sp import DuelGymSP
    env = DuelGymSP(seed=0, obs_mode="kin", action_mode="absolute", ema_alpha=1.0, slew=0.0,
                    max_returns=25, max_actions_total=4000)
    pol = lp.make_policy(THETA)
    t0 = time.time()
    env.reset(seed0)
    t_build = time.time() - t0
    t1 = time.time()
    rets = []
    for j in range(k):
        env.reset_fast(seed0 + j)
        _, _, info = env.collect(pol, record=False)
        rets.append(info["returns"])
    t_runs = time.time() - t1
    return t_build, t_runs, float(np.mean(rets)), os.getpid()


def main():
    global THETA
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    ns = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,2,4,8,16").split(",")]
    THETA = np.load(os.path.join(HERE, "rl/v4_init.npz"))["theta"]
    ctx = mp.get_context("fork")
    print("K=%d rallies per worker" % k, flush=True)
    for n in ns:
        t0 = time.time()
        with ctx.Pool(n) as pool:
            out = pool.map(_work, [(k, 60000 + 40 * i) for i in range(n)])
        wall = time.time() - t0
        builds = [o[0] for o in out]
        runs = [o[1] for o in out]
        per_ep = sum(runs) / (n * k)
        print("N=%2d  wall %.1fs  build %.1fs  per-episode-in-worker %.2fs  effective %.2fs/ep "
              "(serial would be %.2fs)  returns %.2f" % (
                  n, wall, max(builds), per_ep, wall / (n * k), np.mean(runs) / k, np.mean([o[2] for o in out])),
              flush=True)


if __name__ == "__main__":
    main()
