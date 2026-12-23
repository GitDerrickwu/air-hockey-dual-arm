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

# Observation camera: straight-down over OUR half, framed on the reachable part
# of the rink (y in [-0.5, 0.62]).  0.80 rad vertical fov at 1.32 m above the
# surface covers 1.12 m, so the pixels->table mapping is a fixed linear map and
# the puck is ~13 px across once resized to 224.  A 2.6 deg tilt in y is kept so
# the camera basis stays well conditioned (a perfectly vertical view makes
# left = cross(up, fwd) degenerate).
TOP_CAM_POS = np.array([0.0, 0.00, 2.064])
TOP_CAM_TGT = np.array([0.0, 0.06, 0.74])
TOP_CAM_FOVY = 0.80
TOP_W, TOP_H = 240, 240
TRAIN_Q_HOME = np.array([-1.323, 0.347, -1.561, -0.338, -1.571, 0.248])


def grab(task):
    """(top-down head image, wrist image).

    The head frame comes from our own bird's-eye camera rather than the env's
    head_camera: the env camera is an oblique view whose pixel->table scale
    changes with depth, which is exactly the ambiguity that made the puck's
    lateral position hard to read.
    """
    wrist = np.asarray(task.get_obs()["observation"]["right_camera"]["rgb"], np.uint8)
    cam = getattr(task, "_top_cam", None)
    if cam is None:
        return wrist, wrist
    task.scene.update_render()
    cam.take_picture()
    head = (np.clip(cam.get_picture("Color")[..., :3], 0.0, 1.0) * 255).astype(np.uint8)
    return head, wrist


def joint_state(task):
    q = np.asarray(task.robot.get_right_arm_jointState(), np.float32)
    if q.shape[0] == 6:
        q = np.concatenate([q, np.array([GRIPPER], np.float32)])
    return q


def add_top_camera(task):
    """Attach the observation camera; returns it (also kept on task)."""
    import sapien
    cam = task.scene.add_camera("top_cam", TOP_W, TOP_H, TOP_CAM_FOVY, 0.05, 20.0)
    pos = TOP_CAM_POS.copy()
    fwd = TOP_CAM_TGT - pos
    fwd /= np.linalg.norm(fwd)
    lft = np.cross(np.array([0.0, 0.0, 1.0]), fwd)
    lft /= np.linalg.norm(lft)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = fwd, lft, np.cross(fwd, lft), pos
    cam.entity.set_pose(sapien.Pose(m))
    task._top_cam = cam
    return cam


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
    add_top_camera(task)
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
