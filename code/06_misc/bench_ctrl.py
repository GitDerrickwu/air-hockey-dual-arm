"""Where a rollout's milliseconds go: the controller, the physics, the scene build."""
import os
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

import lever_policy_lin as lp

th = np.load("rl/lin_init.npz")["theta"]
pol = lp.make_policy(th)
obs = np.zeros(16, dtype=np.float32)
obs[11], obs[13], obs[15] = 0.1, 0.3, 0.5

n = 200000
t0 = time.time()
for _ in range(n):
    pol(obs)
dt = (time.time() - t0) / n
print("CTRL %.1f us per decision  (21-parameter policy, numpy)" % (dt * 1e6))
print("CTRL vectorised over a batch of 1e6 states: ", end="", flush=True)
big = np.tile(obs, (1000000, 1))
t0 = time.time()
L = lp.levers_of(th, big)
print("%.1f us per state" % ((time.time() - t0) / 1e6 * 1e6))
