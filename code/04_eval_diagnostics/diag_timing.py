#!/usr/bin/env python3
"""Diagnose timing: log puck + mallet + commanded joints every policy frame.

Reuses the exact rollout harness (pi05_rollout_single) so nothing about the
control path changes -- only extra bookkeeping. Purpose: find out whether a
miss is "swung too early", "swung too late", or "wrong place".

usage: diag_timing.py --port 8781 --tag t2500 --seeds 60002,60013,60014
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import pi05_rollout_single as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8781)
    ap.add_argument("--seeds", default="60002")
    ap.add_argument("--tag", default="diag")
    ap.add_argument("--steps", type=int, default=110)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--out", default="/dev/shm/fw/diag")
    args = ap.parse_args()

    client = R.PolicyClient(args.host, args.port)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for seed in [int(s) for s in args.seeds.split(",")]:
        task = R.build_env(seed)
        inc = R.serve(task)
        q_prev = R.joint_state(task)[:6]
        queue = []
        prev_head = None
        log = []
        t0 = time.time()

        for frame in range(args.steps):
            head, wrist = R.grab_views(task)
            if not queue:
                stack = np.stack([head if prev_head is None else prev_head, head]).astype(np.uint8)
                obs = {
                    "observation/state": R.joint_state(task),
                    "observation/image": stack,
                    "observation/wrist_image": wrist,
                    "prompt": R.INSTRUCTION,
                }
                o = client.infer(obs)
                chunk = np.asarray(o["actions"], dtype=np.float32)
                queue = [chunk[i] for i in range(min(args.replan, chunk.shape[0]))]

            prev_head = head
            action = queue.pop(0)
            q_prev = R.push_action(task, action, q_prev)

            mp = np.asarray(task.mallet.get_pose().p, np.float64)
            mq = np.asarray(task.mallet.get_pose().q, np.float64)
            p = np.asarray(task.puck.pose.p, np.float64)
            v = np.asarray(task.puck_physics.linear_velocity, np.float64)
            qa = np.asarray(task.robot.get_right_arm_jointState(), np.float32)
            log.append(dict(f=frame,
                            puck=[float(x) for x in p[:2]],
                            pv=[float(x) for x in v[:2]],
                            mallet=[float(x) for x in mp],
                            mq=[float(x) for x in mq],
                            q_cmd=[float(x) for x in np.asarray(action[:6], np.float32)],
                            q_act=[float(x) for x in qa[:6]],
                            touch=bool(task.shot_contact),
                            scored=bool(task.goal_scored),
                            conceded=bool(task.conceded)))
            if task.goal_scored or task.conceded:
                break

        (out / ("%s_seed%d.json" % (args.tag, seed))).write_text(json.dumps(log))
        print("seed %d: %d frames %.1fs touch=%s" % (seed, len(log), time.time() - t0,
                                                     log[-1]["touch"]), flush=True)


if __name__ == "__main__":
    main()
