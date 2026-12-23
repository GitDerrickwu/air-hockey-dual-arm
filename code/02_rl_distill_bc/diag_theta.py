"""What the ES run moved the levers to: theta0 vs the current mean, in lever space."""
import numpy as np

import lever_policy_lin as lp

d = np.load("rl/lin2.npz", allow_pickle=True)
th0 = lp.init_theta()
th = d["theta"]
best = d["best"]
rng = np.random.default_rng(0)
import distill  # noqa: E402

distill.rng = rng
obs, _, _ = distill.sample(20000)
on = obs.numpy()

for name, t in (("theta0", th0), ("mu", th), ("best", best)):
    L = lp.levers_of(t, on)
    print("%-7s hit_y %+.4f (p05 %+.3f p95 %+.3f)  aim_x %+.4f (p05 %+.3f p95 %+.3f)  ret %.3f (p05 %.3f p95 %.3f)  |theta| %.2f" % (
        name, L[:, 0].mean(), np.percentile(L[:, 0], 5), np.percentile(L[:, 0], 95),
        L[:, 1].mean(), np.percentile(L[:, 1], 5), np.percentile(L[:, 1], 95),
        L[:, 2].mean(), np.percentile(L[:, 2], 5), np.percentile(L[:, 2], 95),
        float(np.abs(t).max())))
print("theta0 3x7:\n", np.round(th0.reshape(7, 3).T, 3))
print("mu 3x7:\n", np.round(np.asarray(th).reshape(7, 3).T, 3))
