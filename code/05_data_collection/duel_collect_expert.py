#!/usr/bin/env python3
"""Collect EXPERT demonstrations in the DUEL scene for pi0.5 training.

v8 (the analytic/MPC controller) drives BOTH arms and runs a full rally. We
record the NEAR (right) arm as if it were the single-arm policy:
  observation/image       = [cam_high(t-1), cam_high(t)]  (training top-down view)
  observation/wrist_image = cam_right_wrist(t)
  observation/state       = 7 joint positions (6 + gripper)
  action                  = joint target issued over the next 40 ms + gripper
All frames are tag=1 (pure expert). The camera is re-pointed to the training
top-down pose and the near arm is settled to the training home pose so the
observations match the single-arm dataset.

usage (robotwin env python):
  python duel_collect_expert.py --seeds 72000,72001,... --out <dir>
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

_argv = sys.argv[:]
sys.argv = [sys.argv[0], "1"]
sys.path.insert(0, "/data/<USER>/smallnet_v3/diag")
sys.path.insert(0, "/data/<USER>/smallnet_v3")
import numpy as np
import duel_v8_auto as V8
sys.argv = _argv

SUB = 10                 # 250 Hz physics / 25 Hz policy
GRIPPER = 0.3
HIT_LINE_Y = -0.075

# training-view camera + home pose (same as pi05_duel.py)
TRAIN_CAM_POS = np.array([0.0, -0.80, 2.45])
TRAIN_CAM_FWD = np.array([0.0, 1.30, -1.71])
TRAIN_CAM_LEFT = np.array([-1.0, 0.0, 0.0])
TRAIN_Q_HOME = np.array([-1.323, 0.347, -1.561, -0.338, -1.571, 0.248])


def grab(task):
    o = task.get_obs()["observation"]
    return (np.asarray(o["head_camera"]["rgb"], np.uint8),
            np.asarray(o["right_camera"]["rgb"], np.uint8))


def joint_state(task):
    q = np.asarray(task.robot.get_right_arm_jointState(), np.float32)
    if q.shape[0] == 6:
        q = np.concatenate([q, np.array([GRIPPER], np.float32)])
    return q


def training_view(task):
    import sapien
    fwd = TRAIN_CAM_FWD / np.linalg.norm(TRAIN_CAM_FWD)
    left = TRAIN_CAM_LEFT / np.linalg.norm(TRAIN_CAM_LEFT)
    up = np.cross(fwd, left)
    m = np.eye(4)
    m[:3, :3] = np.stack([fwd, left, up], axis=1)
    m[:3, 3] = TRAIN_CAM_POS
    pose = sapien.Pose(m)
    for cam in task.cameras.static_camera_list:
        if getattr(cam, "name", "") != "head_camera":
            continue
        try:
            cam.entity.set_pose(pose)
        except AttributeError:
            cam.set_pose(pose)


def settle_home(task, ticks=200):
    for _ in range(ticks):
        task.robot.set_arm_joints(TRAIN_Q_HOME, np.zeros(6, np.float32), "right")
        task._step()


class ExpertSampler:
    """Hook _command (250 Hz right-arm q) + scene.step, sample a 25 Hz dataset."""

    def __init__(self, task):
        self.task = task
        self.real_command = task._command
        self.inner_scene = task.scene
        self.cur_cmd = None          # most recent right-arm q target
        self.tick_n = 0
        self.prev_head = None
        self.rec = []                # list of dicts
        self.cmd_stream = []         # 250 Hz issued q (for next-frame action)
        self.installed = False

    def install(self):
        tap = self
        task = self.task

        def command(tag, q, velocity):
            if tag == "right":
                tap.cur_cmd = np.asarray(q, float).copy()
            return tap.real_command(tag, q, velocity)

        class Proxy:
            def __init__(self, inner):
                object.__setattr__(self, "_inner", inner)
            def __getattr__(self, name):
                if name.startswith("_"):
                    raise AttributeError(name)
                return getattr(object.__getattribute__(self, "_inner"), name)
            def step(self):
                object.__getattribute__(self, "_inner").step()
                tap._sample()

        task._command = command
        task.scene = Proxy(task.scene)
        self.installed = True

    def restore(self):
        self.task._command = self.real_command
        self.task.scene = self.inner_scene
        self.installed = False

    def _sample(self):
        self.tick_n += 1
        cmd = self.cur_cmd if self.cur_cmd is not None else np.asarray(
            self.task.robot.get_right_arm_jointState()[:6], float)
        self.cmd_stream.append(cmd.copy())
        if self.tick_n % SUB == 0:
            head, wrist = grab(self.task)
            stack = np.stack([self.prev_head if self.prev_head is not None else head,
                              head]).astype(np.uint8)
            st = joint_state(self.task)
            self.rec.append({"image": stack, "wrist": wrist,
                             "state": st.copy()})
            self.prev_head = head


def build_labels(sampler):
    """Label each 25 Hz frame with the joint target issued over the NEXT 40 ms."""
    out = []
    n25 = len(sampler.rec)
    for k, r in enumerate(sampler.rec):
        cs = sampler.cmd_stream
        j = (k + 1) * SUB                  # start of next 25 Hz frame in 250 Hz stream
        j2 = min(j + SUB, len(cs))
        if j < len(cs) and j2 > j:
            nxt = np.median(np.asarray(cs[j:j2]), axis=0)
        elif cs:
            nxt = np.asarray(cs[-1])
        else:
            nxt = r["state"][:6]
        act = np.concatenate([np.asarray(nxt, float)[:6], [GRIPPER]]).astype(np.float32)
        out.append({"image": r["image"], "wrist": r["wrist"],
                    "state": r["state"].astype(np.float32),
                    "action": act, "tag": 1})
    return out


def run_one(seed, args):
    task = V8.build_duel(seed)
    training_view(task)
    settle_home(task)
    settle_home(task, ticks=20)
    ctrl = V8.Controller(task)
    sampler = ExpertSampler(task)
    sampler.install()
    info = {"seed": seed}
    try:
        row = V8.run_rally(task, ctrl, args.max_returns)
        duel = (row or {}).get("duel", {}) if isinstance(row, dict) else {}
        info.update(returns=duel.get("returns"), winner=duel.get("winner"),
                    hits=len(getattr(task, "hits", [])))
    except Exception as e:
        info["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        sampler.restore()

    rec = build_labels(sampler)
    info["frames"] = len(rec)
    if args.save_frames and rec:
        np.savez_compressed(
            str(Path(args.out) / ("seed_%d.npz" % seed)),
            image=np.stack([r["image"] for r in rec]),
            wrist=np.stack([r["wrist"] for r in rec]),
            state=np.stack([r["state"] for r in rec]).astype(np.float32),
            action=np.stack([r["action"] for r in rec]).astype(np.float32),
            tag=np.array([r["tag"] for r in rec], np.int8),
            seed=seed)
    print("duel-expert seed %d: %s" % (seed, json.dumps(info)), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True, help="comma-separated seeds")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-returns", type=int, default=12)
    ap.add_argument("--save-frames", action="store_true")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    rows = []
    t0 = time.time()
    for s in seeds:
        rows.append(run_one(s, args))
    (Path(args.out) / "summary.json").write_text(json.dumps(rows, indent=1))
    good = sum(1 for r in rows if r.get("error") is None and r.get("frames", 0) > 20)
    print("=== duel-expert done: %d/%d usable, %.1fs ===" %
          (good, len(rows), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
