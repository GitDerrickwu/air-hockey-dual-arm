#!/usr/bin/env python3
"""Ball-machine evaluation: does the policy put the puck back where the
opponent can intercept it?

Metric (per the agreed definition):
    eligible  -- the puck reached our reachable strike zone, on the table
    contact   -- the mallet actually touched it
    legal     -- after contact the puck left our half, stayed on the table,
                 and came to rest inside the OPPONENT's reachable zone
                 (bounces allowed; a goal is not required, and not rewarded)
    回球率     = legal / eligible        <- the headline number

The executor is reused unchanged from pi05_rollout_boost.py (same 250 Hz
servo, same lateral assist), so this measures the policy, not a new stack.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
import sapien

import pi05_rollout_boost as R
from return_zone import Zone, TABLE_X, TABLE_Y1, PUCK_RADIUS

FAR_END_Y = 1.5
GOAL_WIDTH = 0.28
GOAL_DEPTH = 0.15


def ray_hits_zone(p, v, zone, horizon=3.0, dt=0.01):
    """Would this incoming puck have entered our strike zone if left alone?

    Eligibility must not depend on where the mallet happened to meet it: a
    policy that intercepts early is doing better, not worse.  The puck path is
    essentially straight (friction 0.004 m/s^2, damping 0.005/s), so a ray walk
    is accurate to a millimetre over the 1-2 m that matter.
    """
    if float(v[1]) >= -0.02:
        return False
    n = int(horizon / dt)
    for k in range(1, n + 1):
        t = k * dt
        x = float(p[0]) + float(v[0]) * t
        y = float(p[1]) + float(v[1]) * t
        if not zone.on_table(x, y):
            if y < -0.5:
                return False
            continue
        if zone.our(x, y):
            return True
    return False


def in_far_goal(x, y):
    """A puck that drops into the far goal is a return the opponent cannot take
    -- strictly better than a legal return, so it must not be scored as a miss."""
    return (FAR_END_Y + 0.015 < y < FAR_END_Y + GOAL_DEPTH
            and abs(x) < GOAL_WIDTH / 2.0 - PUCK_RADIUS)

SUB = R.SUB
HZ = R.HZ


def hold(task, q6, n):
    q = np.asarray(q6, float).astype(np.float32)
    z = np.zeros(6, np.float32)
    for _ in range(n):
        task.robot.set_arm_joints(q, z, "right")
        task.scene.step()
        task._after_step()


def puck_pose(task):
    p = np.asarray(task.puck.pose.p, np.float64)
    v = np.asarray(task.puck_physics.linear_velocity, np.float64)
    m = np.asarray(task.mallet.get_pose().p, np.float64)
    mv = np.asarray(task.mallet_physics.linear_velocity, np.float64)
    return p, v, m, mv


def place_puck(task, x, y, vx, vy):
    z = float(task.surface_z + task.PUCK_HALF_HEIGHT + 0.0005)
    task.puck.set_pose(sapien.Pose(np.array([x, y, z], np.float32),
                                   np.array([1.0, 0.0, 0.0, 0.0], np.float32)))
    task.puck_physics.set_linear_velocity(np.array([vx, vy, 0.0], np.float32))
    task.puck_physics.set_angular_velocity([0.0, 0.0, 0.0])
    task.shot_contact = False
    task.contact_position = None
    task.contact_details = None
    task.goal_scored = False
    task.conceded = False
    task.launched = True


SPEED_BINS = ((0.18, 0.32), (0.38, 0.62), (0.80, 1.15))


def sample_trial(rng, zone, idx):
    cells = zone.cells(margin=0)
    tx, ty = cells[rng.integers(0, len(cells))]
    sx = float(rng.uniform(-0.34, 0.34))
    sy = float(rng.uniform(0.80, 1.25))
    lo, hi = SPEED_BINS[idx % len(SPEED_BINS)]
    speed = float(rng.uniform(lo, hi))
    d = np.array([tx - sx, ty - sy, 0.0], float)
    d /= np.linalg.norm(d)
    v = d * speed
    return {"spawn": [sx, sy], "target": [tx, ty], "speed": speed,
            "vel": [float(v[0]), float(v[1])], "bin": ["slow", "mid", "fast"][idx % 3]}


def norm_angle(v_in, v_out):
    d = v_out - v_in
    n = np.linalg.norm(d)
    if n < 1e-6:
        return None, None
    n = d / n
    return float(np.degrees(np.arccos(np.clip(n[1], -1.0, 1.0)))), [float(n[0]), float(n[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--seed", type=int, default=60000)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--frames", type=int, default=260, help="max 25 Hz frames per trial")
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--qdot-cap", type=float, default=3.4)
    ap.add_argument("--lateral", type=float, default=0.8)
    ap.add_argument("--lat-freeze", type=float, default=0.28)
    ap.add_argument("--out", default="/dev/shm/fw/return_eval")
    ap.add_argument("--tag", default="pi05")
    ap.add_argument("--serve", choices=("machine", "incoming"), default="machine",
                    help="machine = my random spread; incoming = the task's own "
                         "narrow serve distribution (to compare with older evals)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    zone = Zone()
    rng = np.random.default_rng(args.seed + 7)
    task = R.build_env(args.seed)
    home6 = np.asarray(task.robot.get_right_arm_jointState()[:6], float)
    hold(task, home6, 300)

    assist = None
    if args.lateral > 0:
        assist = R.LateralAssist(task, gain=args.lateral, freeze=args.lat_freeze)
        assist.calibrate()

    client = R.PolicyClient(args.host, args.port)
    trials = []

    for k in range(args.trials):
        if args.serve == "machine":
            spec = sample_trial(rng, zone, k)
        else:
            inc = R.serve(task)
            spec = {"spawn": [float(inc["position"][0]), float(inc["position"][1])],
                    "target": [float(inc["position"][0]), -0.055],
                    "speed": float(inc.get("speed_m_s", 0.0)),
                    "vel": [float(inc["velocity"][0]), float(inc["velocity"][1])],
                    "bin": "task"}
        hold(task, home6, 150)
        if assist is not None:
            assist.u, assist.uy, assist.last_extra = 0.0, 0.0, None
        if args.serve == "machine":
            place_puck(task, spec["spawn"][0], spec["spawn"][1],
                       spec["vel"][0], spec["vel"][1])
        else:
            task.shot_contact = False
            task.contact_position = None
            task.goal_scored = False
            task.conceded = False

        queue, prev_head, traj = [], None, []
        prev_v = None
        settle_pos = None
        eligible = crossed = False
        contact_idx = None
        settle_idx = None
        last_on_table = None
        v_in = v_out = None
        post_v = []
        mallet_speed_at_contact = None
        contacts = 0
        prev_contact = False
        scored_goal = False

        for frame in range(args.frames):
            head, wrist = R.grab_views(task)
            if not queue:
                stack = np.stack([head if prev_head is None else prev_head, head]).astype(np.uint8)
                out = client.infer({"observation/state": R.joint_state(task),
                                    "observation/image": stack,
                                    "observation/wrist_image": wrist,
                                    "prompt": R.INSTRUCTION})
                chunk = np.asarray(out["actions"], np.float32)
                queue = [chunk[i] for i in range(min(args.replan, chunk.shape[0]))]
            prev_head = head

            action = queue.pop(0)
            extra = assist.update(action) if assist is not None else None
            R.push_action(task, action, np.asarray(task.robot.get_right_arm_jointState()[:6], float),
                          extra, qdot_cap=args.qdot_cap)

            p, v, m, mv = puck_pose(task)
            traj.append([int(frame), float(p[0]), float(p[1]), float(v[0]), float(v[1]),
                         float(m[0]), float(m[1]), float(m[2]),
                         float(mv[0]), float(mv[1]), float(mv[2])])

            on_tab = zone.on_table(p[0], p[1])
            if contact_idx is not None and in_far_goal(p[0], p[1]):
                scored_goal = True
            if on_tab:
                last_on_table = [float(p[0]), float(p[1])]
            if not eligible and contact_idx is None and ray_hits_zone(p, v, zone):
                eligible = True
            if task.shot_contact and not prev_contact:
                contacts += 1
                if contact_idx is None:
                    contact_idx = len(traj) - 1
                    post_v = []
                    # the impulse happened inside this frame's substeps, so the
                    # pre-impact velocity is last frame's, not this one's
                    v_in = (prev_v.copy() if prev_v is not None else v.copy())
                    mallet_speed_at_contact = float(np.linalg.norm(mv))
            prev_contact = bool(task.shot_contact)
            prev_v = v.copy()
            # the impulse can straddle frames: take the fastest velocity in the
            # few frames after impact, otherwise a 1.5 m return can read 0.11.
            if contact_idx is not None and len(post_v) < 4:
                post_v.append(v.copy())
                if len(post_v) == 4:
                    pk = int(np.argmax([np.linalg.norm(u) for u in post_v]))
                    v_out = post_v[pk]
            if contact_idx is not None and p[1] > 0.02:
                crossed = True

            # constant-magnitude friction keeps nudging a nearly stopped puck,
            # so "where it came to rest" must be latched the first time it is
            # slow, not read 10 s later after it has drifted back.
            if crossed and settle_pos is None and float(np.linalg.norm(v)) < 0.10:
                settle_pos = [float(p[0]), float(p[1])]

            settled = (crossed and float(np.linalg.norm(v)) < 0.10)
            if settled or scored_goal:
                settle_idx = frame
                break
            # a serve that is too slow to ever reach us: do not spend 12 s on it
            if (not eligible and float(np.linalg.norm(v)) < 0.12
                    and float(np.linalg.norm(p[:2] - np.asarray(spec["target"]))) > 0.25):
                break

        final = settle_pos or (last_on_table if last_on_table is not None
                               else [float(p[0]), float(p[1])])
        ang, nrm = (norm_angle(v_in, v_out) if (v_in is not None and v_out is not None)
                    else (None, None))
        rec = dict(spec)
        rec.update({
            "trial": k, "eligible": bool(eligible), "contact": contacts > 0,
            "contacts": contacts, "crossed": bool(crossed),
            "final": [round(final[0], 3), round(final[1], 3)],
            "end": (last_on_table if last_on_table is not None
                    else [round(float(p[0]), 3), round(float(p[1]), 3)]),
            "final_in_opp": bool(zone.opp(final[0], final[1])),
            "final_on_table": bool(zone.on_table(final[0], final[1])),
            "pass_opp": bool(any(zone.opp(r[1], r[2]) and zone.on_table(r[1], r[2])
                                 for r in traj)),
            "into_goal": bool(scored_goal),
            "contact_idx": contact_idx,
            "backward": bool(final[1] < -0.05),
            "normal_deg": (round(ang, 1) if ang is not None else None),
            "mallet_speed": (round(mallet_speed_at_contact, 3)
                             if mallet_speed_at_contact is not None else None),
            "vout": (round(float(np.linalg.norm(v_out)), 3) if v_out is not None else None),
            "frames": len(traj),
            "traj": traj,
        })
        rec["legal"] = bool(rec["eligible"] and rec["contact"] and rec["crossed"]
                            and (rec["into_goal"]
                                 or (rec["final_on_table"] and rec["final_in_opp"])))
        trials.append(rec)
        print("  trial %2d %-4s spd %.2f -> tgt(%+.2f,%+.2f) | elig %d cont %d cross %d "
              "final(%+.2f,%+.2f) opp %d | rev %s"
              % (k, spec["bin"], spec["speed"], spec["target"][0], spec["target"][1],
                 rec["eligible"], rec["contact"], rec["crossed"],
                 rec["final"][0], rec["final"][1], rec["final_in_opp"],
                 "OK" if rec["legal"] else "-"), flush=True)

    elig = [t for t in trials if t["eligible"]]
    legal = [t for t in elig if t["legal"]]
    contacted = [t for t in elig if t["contact"]]
    normals = [t["normal_deg"] for t in contacted if t["normal_deg"] is not None]
    vouts = [t["vout"] for t in contacted if t["vout"] is not None]
    summary = {
        "seed": args.seed, "qdot_cap": args.qdot_cap, "lateral": args.lateral,
        "serve": args.serve,
        "trials": len(trials), "eligible": len(elig), "contact": len(contacted),
        "legal": len(legal),
        "return_rate": round(len(legal) / len(elig), 3) if elig else None,
        "contact_rate": round(len(contacted) / len(elig), 3) if elig else None,
        "into_goal": int(sum(1 for t in elig if t["into_goal"])),
        "backward": int(sum(1 for t in elig if t["backward"])),
        "crossed_rate": round(sum(t["crossed"] for t in elig) / len(elig), 3) if elig else None,
        "normal_deg_med": round(float(np.median(normals)), 1) if normals else None,
        "normal_within_10": int(sum(1 for a in normals if a <= 10.0)),
        "vout_med": round(float(np.median(vouts)), 3) if vouts else None,
        "by_bin": {},
    }
    bins = ("slow", "mid", "fast") if args.serve == "machine" else ("task",)
    for b in bins:
        sub = [t for t in elig if t["bin"] == b]
        summary["by_bin"][b] = {
            "n": len(sub),
            "legal": sum(1 for t in sub if t["legal"]),
            "contact": sum(1 for t in sub if t["contact"]),
        }
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(args.out, "trials.jsonl"), "w") as fh:
        for t in trials:
            fh.write(json.dumps(t) + "\n")

    print("\n=== return eval seed %d | %d trials, %d eligible ===" % (args.seed, len(trials), len(elig)))
    print("  回球率 %.3f  (%d/%d)   接触率 %.3f   过中线率 %.3f"
          % (summary["return_rate"] or 0, len(legal), len(elig),
             summary["contact_rate"] or 0, summary["crossed_rate"] or 0))
    print("  法线中位 %s deg (<=10: %d/%d)   出球中位 %s m/s"
          % (summary["normal_deg_med"], summary["normal_within_10"], len(normals),
             summary["vout_med"]))
    for b, d in summary["by_bin"].items():
        print("  %-4s n=%-2d 接触 %-2d 合格 %-2d" % (b, d["n"], d["contact"], d["legal"]))


if __name__ == "__main__":
    main()
