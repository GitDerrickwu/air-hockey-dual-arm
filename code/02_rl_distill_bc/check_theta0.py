"""theta0 must be the hand-written teacher: same action on realistic puck states."""
import numpy as np

import abs_ctl
import distill
import lever_policy_lin as lp

distill.rng = np.random.default_rng(11)
o, _, (px, py, vx, vy) = distill.sample(20000)
on = o.numpy()

th = lp.init_theta(w_scale=0.0)
L = lp.levers_of(th, on)
print("theta0 levers: hit_y %.5f  aim_x %.5f  ret %.5f  (must be -0.24 / 0 / 0.72)"
      % (L[:, 0].mean(), L[:, 1].mean(), L[:, 2].mean()))

a = np.stack([lp.action_of(th, on[i]) for i in range(4000)])
b = np.stack([abs_ctl.base_from_obs(on[i]) for i in range(4000)])
d = np.abs(a - b)
print("max |action difference| %.3e   mean %.3e" % (np.nanmax(d), np.nanmean(d)))
