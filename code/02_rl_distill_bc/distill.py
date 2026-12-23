"""Give the network its starting behaviour: regress the mallet target of the hand-written
controller from randomly sampled puck states.  No simulation is needed, the controller is a
pure function of the puck state.

python distill.py <out.pt> [samples=1500000] [steps=40000] [threads=4]

The mallet's own inputs are random, so the network learns to ignore them where the
hand-written controller does.  The saved file also holds a check of the vectorised
controller against BaseControllerV3 itself and the regression error in centimetres.
"""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.environ.get("AH_ROOT", "/data/home/ah"))
import abs_ctl  # noqa: E402
from abs_ctl import HIT_Y, KIN_DIM, base_action, base_ref, fan_xy, kin_obs  # noqa: E402
from train_duel import limit_threads, make_actor  # noqa: E402

# Parameters of the hand-written teacher that distill.py may now vary.  BaseControllerV3 in the
# sim package keeps them hard-coded, so the equal-to-the-class check below is run with these
# temporarily reset to the class defaults.
PARAM_KEYS = ("HIT_Y", "AIM_X", "RETURN_SPEED", "L_STROKE", "TAU_S", "BLOCK_X", "BASE_CLIP")
CLASS_DEFAULTS = {"HIT_Y": -0.075, "AIM_X": 0.0, "RETURN_SPEED": 0.72, "L_STROKE": 0.15,
                  "TAU_S": 0.30, "BLOCK_X": -1, "BASE_CLIP": ((-0.30, 0.28), (-0.28, -0.005))}

rng = np.random.default_rng(0)          # reseeded in main(); kept module-level for sample()
LEVER = None                            # an RL teacher's weights, or None for fixed levers

def sample(m):
    """Puck states around the arm's half, by kind:
      approaching, by time to the hit line (also past it, tau < 0)     60%
      close to the "approaching" threshold vy = -0.05                  15%
      almost stalled                                                     10%
      moving away or stalled elsewhere                                   25% of these, see below
    The mallet's own inputs are random, so the network learns to ignore them where the
    hand-written controller does.  Returns observations and the controller's actions."""
    appr = rng.random(m) < 0.75
    speed = rng.uniform(0.03, 1.8, m)
    heading = rng.uniform(-1.25, 1.25, m)                 # radians off "straight at the arm"
    vx, vy = speed * np.sin(heading), -speed * np.cos(heading)
    kind = rng.random(m)
    tau = np.where(kind < 0.35, rng.uniform(-0.3, 0.35, m),
                   np.where(kind < 0.75, rng.uniform(0.35, 1.25, m), rng.uniform(1.25, 3.0, m)))
    near = (rng.random(m) < 0.2) & appr                   # just around the threshold
    k = int(near.sum())
    vy[near] = rng.uniform(-0.25, 0.0, k)
    vx[near] = rng.uniform(-0.6, 0.6, k)
    tau[near] = rng.uniform(-1.0, 2.0, k)
    px = rng.uniform(-0.6, 0.6, m) - vx * tau             # spread by where it crosses, not by x
    py = np.clip(HIT_Y - vy * tau, -0.45, 1.48)
    px = np.clip(px, -0.47, 0.47)
    other = ~appr
    k = int(other.sum())
    px[other] = rng.uniform(-0.47, 0.47, k)
    py[other] = rng.uniform(-0.45, 1.48, k)
    vx[other] = rng.uniform(-1.5, 1.5, k)
    vy[other] = np.where(rng.random(k) < 0.5, rng.uniform(-0.05, 1.5, k), rng.uniform(-0.03, 0.03, k))
    slow = rng.random(m) < 0.05                            # almost stalled pucks
    k = int(slow.sum())
    vx[slow], vy[slow] = rng.uniform(-0.03, 0.03, k), rng.uniform(-0.08, 0.03, k)
    mx, my = rng.uniform(-0.40, 0.26, m), rng.uniform(-0.40, 0.02, m)
    mvx, mvy = rng.normal(0.0, 0.8, m), rng.normal(0.0, 0.5, m)
    yaw, wz = rng.uniform(-1.0, 1.0, m), rng.uniform(-12.0, 12.0, m)
    obs = np.stack([kin_obs(px[i], py[i], vx[i], vy[i], wz[i], mx[i], my[i], mvx[i], mvy[i], yaw[i])
                    for i in range(m)])
    if LEVER is None:
        act = base_action(px, py, vx, vy)
    else:                                   # the same controller, levers driven by the state
        import lever_policy_lin as _lp
        L = _lp.levers_of(LEVER, obs)
        act = _lp.base_action_p(px, py, vx, vy, L[:, 0], L[:, 1], L[:, 2])
    return torch.tensor(obs), torch.tensor(act, dtype=torch.float32), (px, py, vx, vy)


def err_cm(net, o, a):
    """Mean and 95th percentile distance between the network's target and the wanted one."""
    with torch.no_grad():
        pred = torch.tanh(net(o.reshape(-1, KIN_DIM))[0]).numpy()
    x1, y1 = fan_xy(pred)
    x2, y2 = fan_xy(a.numpy())
    d = np.hypot(x1 - x2, y1 - y2) * 100.0
    return float(d.mean()), float(np.percentile(d, 95)), d, pred


def train(net, train_o, train_a, val_o, val_a, steps, every=5000, batch=1024, yaw_w=0.3,
          smooth=0.0, smooth_eps=1.0):
    opt = torch.optim.Adam([p for name, p in net.named_parameters() if name != "log_std"], lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    # yaw is what sets the face normal, i.e. where the puck actually goes; it used to be
    # down-weighted (0.3) because the fixed-lever teacher's yaw was a near-constant.
    w = torch.tensor([1.0, 1.0, yaw_w])
    # A position error is harmless when it is smooth and fatal when it jitters: the mallet
    # target is differentiated at 250 Hz to get the stroke, so 1.4 mm of tick-to-tick noise is
    # 0.35 m/s of phantom mallet speed.  Penalising the change produced by a sub-millimetre
    # puck nudge forces the map to be locally flat, which keeps the stroke the teacher's shape.
    scale = torch.tensor([0.003, 0.0015, 0.005, 0.005] + [0.0] * (KIN_DIM - 4))
    t0 = time.time()
    n = len(train_o)
    mean, p95, _, _ = err_cm(net, val_o, val_a)
    print("before training: mean %.2f cm, 95%% %.2f cm" % (mean, p95), flush=True)
    for it in range(1, steps + 1):
        idx = torch.randint(0, n, (batch,))
        ob = train_o[idx]
        pred = torch.tanh(net(ob)[0])
        loss = (((pred - train_a[idx]) ** 2) * w).sum(1).mean()
        if smooth > 0:
            jitter = (torch.rand(ob.shape) * 2.0 - 1.0) * scale * smooth_eps
            pred2 = torch.tanh(net(ob + jitter)[0])
            pen = ((pred - pred2) ** 2).sum(1).mean()
            # `smooth` reads as "how much the local flatness matters relative to the fit",
            # so 1.0 means the two terms enter the loss with the same weight.
            loss = loss + smooth * pen / (pen.detach() + 1e-12) * loss.detach()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % every == 0 or it == steps:
            mean, p95, _, _ = err_cm(net, val_o, val_a)
            print("step %6d loss %.5f  validation: mean %.2f cm, 95%% %.2f cm  (%.0f s)" % (
                it, float(loss.detach()), mean, p95, time.time() - t0), flush=True)
    # the rows that decide whether the faclet is square on the puck are the ones close to the hit
    with torch.no_grad():
        band = (val_o[:, 4] > -0.06) & (val_o[:, 4] < 0.40)
        if int(band.sum()) > 200:
            m2, p2, _, _ = err_cm(net, val_o[band], val_a[band])
            print("near-hit band (ttc in [-0.06,0.40], %d rows): mean %.2f cm, 95%% %.2f cm" % (
                int(band.sum()), m2, p2), flush=True)


def main():
    global rng, LEVER
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1_500_000
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 40_000
    torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    lever_npz = sys.argv[6] if len(sys.argv) > 6 else ""
    hidden = int(sys.argv[7]) if len(sys.argv) > 7 else 256
    batch = int(sys.argv[8]) if len(sys.argv) > 8 else 1024
    yaw_w = float(sys.argv[9]) if len(sys.argv) > 9 else 0.3
    smooth = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0
    lever_meta = {}
    if lever_npz:
        d = np.load(lever_npz)
        LEVER = d["best"]
        lever_meta = {"npz": os.path.abspath(lever_npz),
                      "theta": [float(x) for x in np.asarray(LEVER).ravel()],
                      "best_val": float(d["best_val"]) if "best_val" in d else None,
                      "best_gen": int(d["best_gen"]) if "best_gen" in d else None}
        print("labelling with the RL teacher %s" % lever_npz, flush=True)
    rng = np.random.default_rng(seed)
    print("sample seed %d, threads %d" % (seed, torch.get_num_threads()), flush=True)

    # the vectorised controller must be the hand-written one -- checked at the class's own
    # constants, so the check stays a real test even when the teacher is run with new ones
    sys.path.insert(0, os.environ.get("AH_PKG", os.path.join(os.environ.get("AH_ROOT", "/data/home/ah"), "pkg", "AUBO_i5H_AirHockey")))
    from base_controller_v3 import BaseControllerV3
    bc = BaseControllerV3()
    _, _, (px, py, vx, vy) = sample(20000)
    live = {k: getattr(abs_ctl, k) for k in PARAM_KEYS}
    try:
        for k, v in CLASS_DEFAULTS.items():
            setattr(abs_ctl, k, v)
        rx, ry, ryaw, _ = base_ref(px, py, vx, vy)
        err = 0.0
        for i in range(len(px)):
            ref, yaw, _, _ = bc.ref([px[i], py[i]], [vx[i], vy[i]])
            err = max(err, abs(ref[0] - rx[i]), abs(ref[1] - ry[i]), abs(yaw - ryaw[i]))
    finally:
        for k, v in live.items():
            setattr(abs_ctl, k, v)
    print("vectorised controller vs BaseControllerV3 (class defaults): max |difference| %.2e" % err, flush=True)
    assert err < 1e-9
    print("teacher parameters in use: %s" % ", ".join("%s=%r" % (k, live[k]) for k in PARAM_KEYS), flush=True)

    train_o, train_a, _ = sample(n)
    val_o, val_a, _ = sample(50000)
    net = make_actor(KIN_DIM, hidden)
    train(net, train_o, train_a, val_o, val_a, steps, batch=batch, yaw_w=yaw_w, smooth=smooth)
    with torch.no_grad():
        net.log_std.fill_(-2.5)
    sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    mean, p95, _, _ = err_cm(net, val_o, val_a)
    torch.save({"nets": {"right": sd, "left": sd}, "step": 0, "kind": "distilled",
                "err_cm": {"mean": mean, "p95": p95}, "vectorised_check": err,
                "teacher": {k: (list(v) if isinstance(v, tuple) else v) for k, v in live.items()},
                "lever": lever_meta,
                "args": {"obs_mode": "kin", "action_mode": "absolute", "ema": 1.0, "slew": 0.0,
                         "hidden": hidden, "batch": batch, "steps": steps, "samples": n, "yaw_w": yaw_w, "smooth": smooth}}, out)
    print("DISTILL_DONE %s  mean %.2f cm  95%% %.2f cm" % (out, mean, p95), flush=True)


if __name__ == "__main__":
    main()
