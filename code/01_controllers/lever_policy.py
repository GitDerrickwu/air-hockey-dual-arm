"""The hand-written controller with three of its levers driven by the puck state.

rl_teacher.py learns this, and distill.py regresses the resulting mallet target afterwards.
The network is deliberately tiny (16 -> 12 -> 3, about 240 weights) because it is trained by
evolution strategies on a few thousand rallies, not by gradients on millions of steps.

Levers, each a function of the 16 inputs of kin_obs:
  hit_y      y of the meeting line       CENTER[0] +- HALF[0]
  aim_x      lateral point aimed at      CENTER[1] +- HALF[1]
  ret_speed  speed the return aims at    CENTER[2] +- HALF[2]

theta = 0 with the bias of the last layer at Z0 reproduces the fixed-lever teacher exactly,
so a run starts from the best hand-tuned controller and can only walk away from it if the
rallies really get longer.
"""
import numpy as np

from abs_ctl import KIN_DIM, base_action_p, puck_from_obs

HID = 12
CENTER = np.array([-0.16, 0.0, 0.72])
HALF = np.array([0.14, 0.30, 0.28])
# fixed-lever teacher the search starts from (abs_ctl defaults of the v4 sweep winner)
HIT_Y0, AIM_X0, RET0 = -0.24, 0.0, 0.72

N1 = KIN_DIM * HID          # 192
N_PARAM = N1 + HID + HID * 3 + 3


def z_of(hit_y, aim_x, ret_speed):
    """Levers -> the network's [-1, 1] output that produces them."""
    return (np.array([hit_y, aim_x, ret_speed], dtype=np.float64) - CENTER) / HALF


def init_theta(hit_y=HIT_Y0, aim_x=AIM_X0, ret_speed=RET0, seed=0, w_scale=1.0):
    """theta0.  Both weight matrices start small but non-zero: with W2 = 0 the levers are
    constant whatever W1 does, so a search would need two lucky steps before the state could
    influence anything.  w_scale = 0 gives exactly the fixed-lever teacher."""
    rng = np.random.default_rng(seed)
    theta = np.zeros(N_PARAM)
    theta[:N1] = rng.normal(0.0, w_scale * 0.25 / np.sqrt(KIN_DIM), N1)
    i2 = N1 + HID
    theta[i2:i2 + HID * 3] = rng.normal(0.0, w_scale * 0.05 / np.sqrt(HID), HID * 3)
    z = np.clip(z_of(hit_y, aim_x, ret_speed), -0.98, 0.98)
    theta[N1 + HID + HID * 3:] = np.arctanh(z)     # b2, so tanh(b2) = z at theta = 0
    return theta


def unpack(theta):
    theta = np.asarray(theta, dtype=np.float64)
    i = 0
    W1 = theta[i:i + N1].reshape(KIN_DIM, HID)
    i += N1
    b1 = theta[i:i + HID]
    i += HID
    W2 = theta[i:i + HID * 3].reshape(HID, 3)
    i += HID * 3
    return W1, b1, W2, theta[i:i + 3]


def levers_of(theta, obs):
    """The three levers for one observation (or a batch of rows)."""
    W1, b1, W2, b2 = unpack(theta)
    h = np.tanh(np.asarray(obs, dtype=np.float64) @ W1 + b1)
    z = np.tanh(h @ W2 + b2)
    return CENTER + np.clip(z, -1.0, 1.0) * HALF


def action_of(theta, obs):
    """Mallet action (place, depth, yaw) for one observation."""
    hy, ax, rs = levers_of(theta, obs)
    px, py, vx, vy = puck_from_obs(obs)
    return base_action_p(px, py, vx, vy, hy, ax, rs)


def make_policy(theta, trace=None):
    """A callable for DuelGymSP: observation -> absolute mallet action."""
    theta = np.asarray(theta, dtype=np.float64)

    def policy(obs):
        a = action_of(theta, obs)
        if trace is not None:
            hy, ax, rs = levers_of(theta, obs)
            trace.append((float(hy), float(ax), float(rs), float(obs[10]), float(obs[11]), float(obs[13])))
        return a

    return policy


def lever_report(theta, n=20000, seed=7):
    """Summary of how the learned levers depend on the state, for the write-up."""
    from distill import sample
    global_rng = np.random.default_rng(seed)
    import distill
    distill.rng = global_rng
    o, _, (px, py, vx, vy) = sample(n)
    L = levers_of(theta, o.numpy())
    appr = o.numpy()[:, 10] > 0.5
    out = {"n": int(n), "approaching": int(appr.sum())}
    for k, name in enumerate(("hit_y", "aim_x", "ret_speed")):
        v = L[:, k]
        va = v[appr] if appr.any() else v
        out[name] = {"mean": float(v.mean()), "std": float(v.std()),
                     "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                     "mean_approaching": float(va.mean()) if len(va) else None,
                     "std_approaching": float(va.std()) if len(va) else None}
    return out
