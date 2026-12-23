"""The hand-written controller with its three levers driven by the incoming puck.

The levers are an affine function of a handful of normalised features of the puck state:

    z  = F(s) @ theta                F: 7 features, theta: 7 x 3
    hit_y, aim_x, ret_speed = CENTER + HALF * clip(z, -1, 1)

so theta has 21 numbers.  A small MLP was tried first and did not work at this budget: with
240 weights a perturbation large enough to change the levers visibly also destroyed the
policy, and the 12-rally estimate was too noisy to tell the two apart.  Twenty-one numbers can
be searched properly in a few thousand rallies.

The map is linear and clipped rather than tanh: with tanh a run that pushed one coefficient to
-9.7 (which happened) pinned that lever at its rail, where every candidate plays the same thing
and the search gets no signal to come back.  Clipping keeps the slope constant everywhere, and
THETA_BOX below keeps theta out of the rails in the first place.

theta with only its bias row set reproduces the fixed-lever teacher exactly, so a run starts
from the tuned controller and can only walk away when rallies really get longer.

Features: bias, the lateral point where the puck crosses the hit line (straight and after side
wall reflections), time to the hit line, puck speed, number of wall bounces, approaching flag,
and the absolute crossing offset.
"""
import numpy as np

from abs_ctl import KIN_DIM, base_action_p, puck_from_obs

N_FEAT = 7
CENTER = np.array([-0.16, 0.0, 0.72])
HALF = np.array([0.14, 0.30, 0.28])
# fixed-lever teacher the search starts from (the v4 sweep winner)
HIT_Y0, AIM_X0, RET0 = -0.24, 0.0, 0.72

N_PARAM = N_FEAT * 3

# The search may move each coefficient this far; with HALF above that is the whole physical
# range of every lever, so a rail can be reached but never overshot into a pinned corner.
THETA_BOX = 1.0


def z_of(hit_y, aim_x, ret_speed):
    """Levers -> the linear-space value that produces them."""
    return (np.array([hit_y, aim_x, ret_speed], dtype=np.float64) - CENTER) / HALF


def init_theta(hit_y=HIT_Y0, aim_x=AIM_X0, ret_speed=RET0, seed=0, w_scale=1.0):
    """Bias row = the fixed teacher's levers, the feature rows zero."""
    theta = np.zeros((N_FEAT, 3))
    theta[0] = np.clip(z_of(hit_y, aim_x, ret_speed), -THETA_BOX, THETA_BOX)
    if w_scale > 0:
        rng = np.random.default_rng(seed)
        theta[1:] = rng.normal(0.0, 0.02 * w_scale, (N_FEAT - 1, 3))
    return theta.ravel()


def feats_of(obs):
    """The 7 features from the 16 kin_obs inputs (batches allowed)."""
    o = np.asarray(obs, dtype=np.float64)
    tau = np.clip(o[..., 11] * 2.0, 0.0, 2.0) / 2.0
    lin = o[..., 12] * 0.5                    # crossing point of the straight path
    bx = o[..., 13] * 0.5                     # crossing point after wall reflections
    nb = o[..., 14] * 3.0 / 3.0               # number of bounces, 0..1
    sp = np.clip(o[..., 15] * 2.0, 0.0, 2.0) / 2.0
    appr = o[..., 10]
    return np.stack([np.ones_like(bx), bx / 0.5, tau, sp, nb, appr, np.abs(bx) / 0.5], axis=-1)


def levers_of(theta, obs):
    """The three levers for one observation (or a batch of rows)."""
    th = np.asarray(theta, dtype=np.float64).reshape(N_FEAT, 3)
    z = feats_of(obs) @ th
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
            trace.append((float(hy), float(ax), float(rs)))
        return a

    return policy


def block_sigma(s):
    """Exploration width, the same on every coefficient.  A smaller width on the bias row was
    tried and is what broke the first run: the ES step divides by sigma, so the row that sets
    the levers got five times the step of the rows that only shape them."""
    return np.full(N_PARAM, s)


def project(theta):
    """Keep the coefficients inside the box (see THETA_BOX)."""
    return np.clip(theta, -THETA_BOX, THETA_BOX)


def lever_report(theta, n=20000, seed=7):
    """How the learned levers depend on the state, for the write-up and for sanity checks."""
    global_rng = np.random.default_rng(seed)
    import distill
    distill.rng = global_rng
    o, _, _ = distill.sample(n)
    on = o.numpy()
    L = levers_of(theta, on)
    appr = on[:, 10] > 0.5
    bxc = on[:, 13] * 0.5
    out = {"n": int(n), "approaching": int(appr.sum())}
    for k, name in enumerate(("hit_y", "aim_x", "ret_speed")):
        v = L[:, k]
        va = v[appr] if appr.any() else v
        out[name] = {"mean": float(v.mean()), "std": float(v.std()),
                     "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
                     "mean_approaching": float(va.mean()) if len(va) else None,
                     "std_approaching": float(va.std()) if len(va) else None}
    # how each lever moves from the middle of the table towards the side walls
    for k, name in enumerate(("hit_y", "aim_x", "ret_speed")):
        centre = L[np.abs(bxc) < 0.05, k]
        edge = L[np.abs(bxc) > 0.30, k]
        out[name]["middle"] = float(centre.mean()) if len(centre) else None
        out[name]["edge"] = float(edge.mean()) if len(edge) else None
    return out
