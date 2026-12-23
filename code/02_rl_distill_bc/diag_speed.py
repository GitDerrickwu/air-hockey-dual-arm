"""Compare the mallet's forward speed at contact between two controllers.

The offline regression error says nothing about how fast the mallet is actually moving when it
meets the puck, and a smoothed (MLP) policy can look accurate on position while being late and
slow on the stroke.  This records both arms' mallet pose per tick for a handful of seeds and
reports the peak forward speed and the speed at the moment the puck reverses.

python diag_speed.py <ckptA> <ckptB> <n_seeds> <seed0>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("AH_ROOT", "/data1/<USER>/ah_gpu"))
import torch  # noqa: E402

import abs_ctl  # noqa: E402
from abs_ctl import KIN_DIM, base_from_obs  # noqa: E402
from duel_gym_sp import DuelGymSP  # noqa: E402
from train_duel import limit_threads, make_actor  # noqa: E402

limit_threads()


def load(path):
    """Returns a dict of per-arm policies; 'teacher'/'fanbase' get the analytic controller."""
    if path in ("teacher", "fanbase"):
        return {t: base_from_obs for t in ("right", "left")}, path
    ck = torch.load(path, map_location="cpu")
    out = {}
    for tag in ("right", "left"):
        hidden = ck["nets"][tag]["l1.weight"].shape[0]
        net = make_actor(KIN_DIM, hidden)
        net.load_state_dict(ck["nets"][tag])
        net.eval()

        def f(o, net=net):
            with torch.no_grad():
                mu, _ = net(torch.tensor(o, dtype=torch.float32).reshape(1, -1))
            return torch.tanh(mu).squeeze(0).numpy()

        out[tag] = f
    return out, os.path.basename(path)


def rally(pol, seed):
    """Run one rally, logging mallet position/velocity and puck velocity per tick."""
    env = DuelGymSP(seed=seed, obs_mode="kin", action_mode="absolute", ema_alpha=1.0, slew=0.0,
                    max_returns=25)
    rec = {"mallet": {"right": [], "left": []}, "puck": [], "tick": 0}

    def hook():
        for tag in ("right", "left"):
            m = env.task.mallets[tag]
            rec["mallet"][tag].append([float(m.pose.p[0]), float(m.pose.p[1])])
        v = env.task.puck_physics.linear_velocity
        rec["puck"].append([float(v[0]), float(v[1])])

    env.reset(seed)
    env.frame_hook = hook
    _, _, info = env.collect(pol, record=False)
    return rec, info


def stroke_stats(rec):
    """Peak speed of the right mallet inside the window before each reversal.

    A reversal is a tick where the puck's y velocity flips from negative to positive, i.e. the
    arm has just sent it back.  The stroke is the 40 ticks (~0.16 s at 250 Hz) before that.
    """
    p = np.array(rec["mallet"]["right"])
    v = np.array(rec["puck"])
    if len(p) < 60:
        return []
    d = np.gradient(p, axis=0) * 250.0          # m/s, 250 Hz ticks
    speed = np.hypot(d[:, 0], d[:, 1])
    out = []
    for i in range(10, len(v)):
        if v[i - 1, 1] < -0.15 and v[i, 1] > 0.15:
            lo = max(0, i - 40)
            out.append((float(speed[lo:i + 1].max()), float(speed[i])))
    return out


def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    s0 = int(sys.argv[4]) if len(sys.argv) > 4 else 73000
    for path in (a_path, b_path):
        pol, name = load(path)
        peaks, at_hit = [], []
        for k in range(n):
            rec, info = rally(pol, s0 + k)
            for peak, at in stroke_stats(rec):
                peaks.append(peak)
                at_hit.append(at)
        peaks, at_hit = np.array(peaks), np.array(at_hit)
        if len(peaks) == 0:
            print("SPEED %-28s no strokes in %d seeds" % (name, n), flush=True)
            continue
        print("SPEED %-28s strokes %3d  peak %.3f (p10 %.3f p90 %.3f)  at-contact %.3f (p10 %.3f p90 %.3f)" % (
            name, len(peaks), peaks.mean(), np.percentile(peaks, 10), np.percentile(peaks, 90),
            at_hit.mean(), np.percentile(at_hit, 10), np.percentile(at_hit, 90)), flush=True)


if __name__ == "__main__":
    main()
