#!/usr/bin/env python3
"""pi0.5 (near arm) vs duel_v8 (far arm) -- a real two-player rally.

duel_v8 still owns the match: it serves, tracks the puck, recovers dead pucks
and scores. We only swap the command channel of the NEAR (right) arm:

  * every joint target v8 would send to the right arm is replaced by the pi0.5
    action for the current 25 Hz frame (held for 10 physics substeps),
  * v8's planner is short-circuited for that arm (Controller.__call__ returns
    False) so it never spends time planning a stroke nobody executes.

The far arm keeps the analytic controller, so the video shows one learned
policy against one scripted expert -- the only meaningful first measurement of
"can the VLA play a rally", since the far arm is guaranteed to return.

usage: python pi05_duel.py --port 8777 --seed 71000 --matches 3 [--video]
env:   DUEL_MAX_RETURNS, DUEL_REPLAN
"""
import argparse
import json
import os
import pickle
import socket
import struct
import sys
import time
from pathlib import Path

# duel_v8_auto parses sys.argv at import time (n_matches, seed0, tag, record).
_argv = sys.argv[:]
sys.argv = [sys.argv[0], "1"]
sys.path.insert(0, "/data/<USER>/smallnet_v3/diag")
sys.path.insert(0, "/data/<USER>/smallnet_v3")
import numpy as np
import duel_v8_auto as V8
sys.argv = _argv

INSTRUCTION = "Intercept the incoming puck and shoot it into the opponent goal."
POLICY_HZ = 25.0
PHYS_HZ = 250.0
SUB = int(round(PHYS_HZ / POLICY_HZ))      # 10 physics substeps per policy frame
GRIPPER = 0.3

# The duel task re-points the overhead camera to a corner for nicer video and
# resets the near arm to a duel-specific ready pose. The policy was trained on
# the single-arm task: top-down camera over the near end, arm at one fixed home
# pose. Both have to be restored or every observation is out of distribution.
TRAIN_CAM_POS = np.array([0.0, -0.80, 2.45])
TRAIN_CAM_FWD = np.array([0.0, 1.30, -1.71])
TRAIN_CAM_LEFT = np.array([-1.0, 0.0, 0.0])
TRAIN_Q_HOME = np.array([-1.323, 0.347, -1.561, -0.338, -1.571, 0.248])


# ------------------------------------------------------------------ socket io
def recvall(sock, n):
    buf = bytearray()
    while len(buf) < n:
        c = sock.recv(min(n - len(buf), 1 << 20))
        if not c:
            raise ConnectionError("policy server closed the connection")
        buf.extend(c)
    return bytes(buf)


def recv_obj(sock):
    (n,) = struct.unpack(">Q", recvall(sock, 8))
    return pickle.loads(recvall(sock, n))


def send_obj(sock, obj):
    p = pickle.dumps(obj, protocol=4)
    sock.sendall(struct.pack(">Q", len(p)) + p)


class PolicyClient:
    def __init__(self, host, port):
        self.sock = socket.create_connection((host, port), timeout=1800)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print("connected to policy server %s:%d" % (host, port), flush=True)

    def infer(self, obs):
        send_obj(self.sock, obs)
        return recv_obj(self.sock)


# ------------------------------------------------------------------ policy arm
class NearArmPolicy:
    """Feeds the right arm with pi0.5 actions; samples one frame per 10 steps."""

    def __init__(self, task, client, replan=5):
        self.task = task
        self.client = client
        self.replan = replan
        self.queue = []
        self.prev_head = None
        self.target = None
        self.tick_n = 0
        self.infer_ms = []
        self.chunks = 0
        self.error = None
        self.q0 = None
        self.travel = 0.0
        self.cmds = 0

    def track(self, now):
        """How far the arm actually moved from its starting pose (radians)."""
        if self.q0 is None:
            self.q0 = np.asarray(now, float).copy()
        self.cmds += 1
        self.travel = max(self.travel, float(np.max(np.abs(np.asarray(now, float) - self.q0))))

    def on_step(self):
        self.tick_n += 1
        if self.tick_n % SUB:
            return
        if not self.queue:
            try:
                self._infer()
            except Exception as e:          # keep the rally alive; report at the end
                self.error = "%s: %s" % (type(e).__name__, e)
                self.queue = []
                return
        if self.queue:
            self.target = self.queue.pop(0)

    def _infer(self):
        task = self.task
        obs = task.get_obs()["observation"]
        head = np.asarray(obs["head_camera"]["rgb"], np.uint8)
        wrist = np.asarray(obs["right_camera"]["rgb"], np.uint8)
        prev = head if self.prev_head is None else self.prev_head
        stack = np.stack([prev, head]).astype(np.uint8)
        state = np.asarray(task.robot.get_right_arm_jointState(), np.float32)
        if state.shape[0] == 6:
            state = np.concatenate([state, np.array([GRIPPER], np.float32)])
        out = self.client.infer({
            "observation/state": state,
            "observation/image": stack,
            "observation/wrist_image": wrist,
            "prompt": INSTRUCTION,
        })
        self.prev_head = head
        self.infer_ms.append(1000.0 * float(out.get("infer_s", 0.0)))
        chunk = np.asarray(out["actions"], np.float32)
        self.queue = [chunk[i] for i in range(min(self.replan, chunk.shape[0]))]
        self.chunks += 1


def install(task, arm):
    """Route the right arm's joint targets through pi0.5.

    v8's planner is silenced for the right arm, so nothing else ever calls
    task._command('right', ...). The target therefore has to be pushed here on
    every 250 Hz tick -- exactly what the single-arm harness does with
    robot.set_arm_joints(q, qdot, 'right').
    """
    orig_step = task._step

    def step():
        tgt = arm.target
        if tgt is not None:
            q = np.asarray(tgt[:6], float)
            now = np.asarray(task.robot.get_right_arm_jointState()[:6], float)
            qdot = np.clip((q - now) * POLICY_HZ, -3.0, 3.0)
            task.robot.set_arm_joints(q, qdot, "right")
            arm.track(now)
        out = orig_step()
        arm.on_step()
        return out

    task._step = step


def silence_right_planner():
    """v8 must not plan strokes for an arm it no longer controls."""
    orig_call = V8.Controller.__call__

    def call(self, tag="right", recover=False, mode=None):
        if tag == "right":
            return False
        return orig_call(self, tag, recover, mode)

    V8.Controller.__call__ = call


def training_view(task):
    """Point the overhead camera back at the pose the policy was trained on."""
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
        print("head camera re-pointed to the training view", flush=True)


def settle_home(task, ticks=200):
    """Drive the near arm to the training home pose before the serve."""
    for _ in range(ticks):
        task.robot.set_arm_joints(TRAIN_Q_HOME, np.zeros(6), "right")
        task._step()
    q = np.asarray(task.robot.get_right_arm_jointState()[:6], float)
    print("settled right arm: err=%.3f rad" % float(np.max(np.abs(q - TRAIN_Q_HOME))), flush=True)


# ------------------------------------------------------------------ one match
def run_match(seed, client, args, out_dir):
    task = V8.build_duel(seed)
    training_view(task)
    settle_home(task)
    ctrl = V8.Controller(task)
    arm = NearArmPolicy(task, client, args.replan)
    # Hold the start pose until the first chunk arrives, otherwise the arm sags.
    hold = np.asarray(task.robot.get_right_arm_jointState(), np.float32).copy()
    if hold.shape[0] == 6:
        hold = np.concatenate([hold, np.array([GRIPPER], np.float32)])
    arm.target = hold
    arm.q0 = hold[:6].copy()
    install(task, arm)

    writer = real_scene = None
    video_path = None
    if args.video:
        import imageio.v2 as iio
        video_path = str(out_dir / ("duel_%s_seed%d.mp4" % (args.tag, seed)))
        cam = V8.add_camera(task)
        real_scene = task.scene
        writer = iio.get_writer(video_path, fps=12, macro_block_size=1)
        task.scene = V8.Recorder(real_scene, cam, writer, V8.VID_EVERY)

    t0 = time.time()
    row = V8.run_rally(task, ctrl, args.max_returns)
    wall = time.time() - t0

    if writer is not None:
        try:
            writer.close()
        except Exception:
            pass

    near_hits = sum(1 for h in getattr(task, "hits", []) if h.get("player") == "right")
    far_hits = sum(1 for h in getattr(task, "hits", []) if h.get("player") == "left")
    duel = (row or {}).get("duel", {}) if isinstance(row, dict) else {}
    try:
        end = [float(x) for x in np.asarray(task.puck.pose.p)[:2]]
    except Exception:
        end = [0.0, 0.0]

    rec = dict(seed=seed, returns=duel.get("returns", len(getattr(task, "hits", []))),
               winner=duel.get("winner", getattr(task, "winner", None)),
               end_reason=duel.get("end_reason"),
               resets=duel.get("resets"), whiffs=duel.get("whiffs"),
               near_hits=near_hits, far_hits=far_hits,
               near_goal=bool(getattr(task, "goal_scored", False)),
               near_conceded=bool(getattr(task, "conceded", False)),
               end=end, wall_s=round(wall, 1),
               chunks=arm.chunks,
               arm_travel=round(float(arm.travel), 3),
               arm_cmds=arm.cmds,
               infer_ms=(round(float(np.mean(arm.infer_ms)), 1) if arm.infer_ms else None),
               error=arm.error, video=video_path)
    print("match seed %d: returns=%s winner=%s near_hits=%d far_hits=%d "
          "goal=%s conceded=%s chunks=%d travel=%.2frad infer=%.0fms wall=%.0fs%s"
          % (seed, rec["returns"], rec["winner"], near_hits, far_hits,
             rec["near_goal"], rec["near_conceded"], rec["chunks"],
             rec["arm_travel"], rec["infer_ms"] or -1, wall,
             (" ERR " + arm.error) if arm.error else ""),
          flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--seed", type=int, default=71000)
    ap.add_argument("--matches", type=int, default=3)
    ap.add_argument("--max-returns", type=int, default=int(os.environ.get("DUEL_MAX_RETURNS", "20")))
    ap.add_argument("--replan", type=int, default=int(os.environ.get("DUEL_REPLAN", "5")))
    ap.add_argument("--tag", default="pi05")
    ap.add_argument("--out", default="/dev/shm/fw/duel")
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    client = PolicyClient(args.host, args.port)
    silence_right_planner()

    rows = []
    for m in range(args.matches):
        rows.append(run_match(args.seed + m, client, args, out_dir))

    n = len(rows)
    print("=== duel %d matches: near_goals %d  near_hits %d  far_hits %d  mean_returns %.1f ==="
          % (n, sum(r["near_goal"] for r in rows), sum(r["near_hits"] for r in rows),
             sum(r["far_hits"] for r in rows),
             float(np.mean([r["returns"] or 0 for r in rows]))), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=1))
    print("DUEL_OK", flush=True)


if __name__ == "__main__":
    main()
