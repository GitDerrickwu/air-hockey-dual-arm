"""Same rally, CPU vs GPU PhysX: how much of a rollout the physics backend actually is.

    python bench_backend.py cpu 700
    python bench_backend.py gpu 700

Prints per-tick cost and the rally length, so a backend that changes physics is visible too.
"""
import os
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

backend = sys.argv[1] if len(sys.argv) > 1 else "cpu"
n_ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 700

import sapien.physx as px

if backend == "gpu":
    px.set_gpu_memory_config()
    px.enable_gpu()

import lever_policy_lin as lp
from duel_gym_sp import DuelGymSP

th = np.load("rl/lin_init.npz")["theta"]
pol = lp.make_policy(th)
env = DuelGymSP(seed=200, obs_mode="kin", action_mode="absolute", ema_alpha=1.0, slew=0.0,
                max_returns=25, max_actions_total=4000)

print("BACKEND %s  physx gpu flag %s" % (backend, px.is_gpu_enabled()), flush=True)
t_build = time.time()
env.reset(73100)
build = time.time() - t_build

# per-tick cost: drive the same policy and time the task's own step
bodies = env.task.robot.players["right"].right_entity
step = env.task._step
t0 = time.time()
k = 0
for k in range(1, n_ticks + 1):
    for tag, arm in env.arms.items():
        act = pol(arm.obs())
        env.policy[tag] = act
    try:
        env.task._step()
    except Exception:
        break
tick = (time.time() - t0) / max(1, k)
print("BACKEND %s  build %.2fs  %d ticks  %.3f ms/tick  (physics+IK+control)"
      % (backend, build, k, tick * 1e3), flush=True)

t1 = time.time()
_, _, info = env.collect(pol, record=False)
wall = time.time() - t1
print("BACKEND %s  one full rally: %.2fs  ticks %d  returns %d  %.2f ms/tick"
      % (backend, wall, info["ticks"], info["returns"], wall / max(1, info["ticks"]) * 1e3), flush=True)
