#!/usr/bin/env python3
"""Single-arm pi0.5 rollout: the trained VLA plays a real serve.

Runs in the robotwin env (sapien). The policy lives in a separate process in the
openpi env (JAX) and is reached over loopback -- see pi05_server.py. Everything
else matches fw_rollout_single.py: the same env builder, the same 250 Hz servo
push, the same serve, so the two policies stay comparable.

Observation contract (must match AirHockeyInputs / the training data):
  observation/state           7 = 6 joint angles + gripper(0.3)
  observation/image           (2, H, W, 3) uint8 = [cam_high(t-1), cam_high(t)]
  observation/wrist_image     (H, W, 3) uint8 = cam_right_wrist(t)
  prompt                      fixed task string
"""
import argparse
import json
import math
import os
import pickle
import socket
import struct
import sys
import time
from pathlib import Path

PKG = "/data/<USER>/robotwin_env/AUBO_i5H_AirHockey_pkg/AUBO_i5H_AirHockey"
SMALLNET = "/data/<USER>/smallnet_v3"

os.chdir(PKG)
sys.path.insert(0, PKG)
sys.path.insert(0, SMALLNET)

import numpy as np
import sapien

import s1_common as S1

INSTRUCTION = "Intercept the incoming puck and shoot it into the opponent goal."
SUB = 10               # 250 Hz physics substeps per 25 Hz policy frame
HZ = 250.0 / SUB
GRIPPER = 0.3          # constant 7th dim in the dataset


def wrap_pi(a):
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------- socket io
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


# ---------------------------------------------------------------- env
def build_env(seed):
    args = S1.load_args(Path(PKG), os.path.join(PKG, "task_config"))
    from envs import air_hockey as task_module
    task = task_module.air_hockey()
    task.setup_demo(now_ep_num=0, seed=seed, **args)
    if not hasattr(task, "launched"):
        task.launched = False
    add_top_camera(task)
    return task


def serve(task):
    inc = task.incoming
    task.puck.set_pose(sapien.Pose(np.asarray(inc["position"], np.float32),
                                   np.array([1.0, 0.0, 0.0, 0.0], np.float32)))
    task.puck_physics.set_linear_velocity(np.asarray(inc["velocity"], np.float32))
    task.puck_physics.set_angular_velocity([0.0, 0.0, float(inc["spin_rad_s"])])
    task.phase = "incoming"
    task.launched = True
    return inc


def push_action(task, action, q_prev, extra=None):
    """Servo one 25 Hz action at 250 Hz.

    `extra` is an optional (6,) joint-space bias that is ramped in linearly over
    the substeps, so the correction never becomes a 25 Hz stair-step.
    """
    q = np.asarray(action[:6], dtype=np.float32)
    if extra is None:
        qdot = np.clip((q - q_prev) * HZ, -3.0, 3.0).astype(np.float32)
        for _ in range(SUB):
            task.robot.set_arm_joints(q, qdot, "right")
            task.scene.step()
            task._after_step()
        return q
    prev_q = q_prev
    for k in range(SUB):
        qc = (q + extra * ((k + 1) / SUB)).astype(np.float32)
        qdot = np.clip((qc - prev_q) * 250.0, -3.0, 3.0).astype(np.float32)
        task.robot.set_arm_joints(qc, qdot, "right")
        task.scene.step()
        task._after_step()
        prev_q = qc
    return (q + extra).astype(np.float32)


class LateralAssist:
    """Closed-loop x-alignment of the mallet layered on top of the policy.

    Diagnostic only: the policy under-tracks the puck sideways by ~10 cm on the
    misses, so this servo pushes the mallet towards the predicted crossing point
    by at most `cap` metres.  It never touches y and is off after contact.

    The joint->cartesian Jacobian is measured **in the simulator** (6 short
    probes before the serve).  The mplib/pinocchio model that ships with this
    URDF does not reproduce the scene: a joint move it predicts as +3.0 cm in x
    shows up as -2.9 cm in the physics, so the analytic route is unusable.
    """

    def __init__(self, task, gain=0.8, cap=0.05, y_ref=-0.13, freeze=0.0,
                 v_hit=0.0, kv=1.0, cap_y=0.10, z_gain=0.45, z_cap=0.010):
        self.task = task
        self.gain, self.cap, self.y_ref = gain, cap, y_ref
        self.freeze = freeze
        self.v_hit, self.kv, self.cap_y = v_hit, kv, cap_y
        self.z_gain, self.z_cap = z_gain, z_cap
        self.last_extra = None
        self.u, self.uy = 0.0, 0.0
        self.p_mal_prev = None
        self.jac = None
        self.z_ref = None
        self.z_f = None
        self.log = []

    # ---------------------------------------------------------------- probing
    def _hold(self, q, ticks):
        q = np.asarray(q, np.float32)
        for _ in range(ticks):
            self.task.robot.set_arm_joints(q, np.zeros(6, np.float32), "right")
            self.task.scene.step()
            self.task._after_step()

    def _mallet_xyz(self):
        return np.asarray(self.task.mallet.get_pose().p, float)

    def _mallet_yaw(self):
        w, x, y, z = [float(v) for v in self.task.mallet.get_pose().q]
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def calibrate(self, step=0.01, settle=90):
        q0 = np.asarray(self.task.robot.get_right_arm_jointState()[:6], float)
        x0 = self._mallet_xyz()
        J = np.zeros((3, 6))
        for j in range(6):
            qq = q0.copy()
            qq[j] += step
            self._hold(qq, settle)
            J[:, j] = (self._mallet_xyz() - x0) / step
        self._hold(q0, settle)
        self.jac = J
        self.z_ref = float(self._mallet_xyz()[2])
        drift = float(np.linalg.norm(self._mallet_xyz() - x0))
        print("  lateral: |Jx| %.3f  J=\n%s\n  restore drift %.4f m"
              % (np.linalg.norm(J[0]),
                 np.array2string(J, precision=3, suppress_small=True, prefix="    "), drift),
              flush=True)
        return J

    # ---------------------------------------------------------------- control
    def pinv(self, w=None):
        """(6,4) pseudo-inverse: joint bias per metre / radian of mallet motion."""
        J = self.jac if w is None else self.jac * np.asarray(w, float)[:, None]
        return J.T @ np.linalg.inv(J @ J.T + 0.02 ** 2 * np.eye(J.shape[0]))

    def basis(self):
        """(6,) joint direction that moves the mallet +1 m in world x."""
        return self.pinv() @ np.array([1.0, 0.0, 0.0, 0.0])

    def wanted_x(self):
        task = self.task
        p = np.asarray(task.puck.pose.p, float)
        v = np.asarray(task.puck_physics.linear_velocity, float)
        if v[1] < -0.05:
            t = (self.y_ref - p[1]) / v[1]
            if t > 0.0:
                return p[0] + v[0] * min(t, 0.6)
        return p[0]

    def update(self, q_cmd=None):
        task = self.task
        if task.shot_contact or task.goal_scored:
            self.u = 0.0
            return None
        p = np.asarray(task.puck.pose.p, float)
        if not (-0.35 < p[1] < 0.70):
            self.u = 0.0
            return None
        x_des = self.wanted_x()
        p_mal = self._mallet_xyz()
        x_now = float(p_mal[0])
        v = np.asarray(task.puck_physics.linear_velocity, float)
        ttc = ((self.y_ref - float(p[1])) / float(v[1])) if v[1] < -0.05 else 9.9
        if self.freeze > 0 and ttc < self.freeze and self.last_extra is not None:
            # The swing is already running. Keep the last bias instead of
            # re-solving every frame: a live x servo resists the forward motion
            # through the kinematic coupling and turns drives into deflections.
            return self.last_extra
        err = float(np.clip(x_des - x_now, -0.12, 0.12))
        self.u = float(np.clip(self.gain * err, -self.cap, self.cap))
        # forward-speed integrator: the policy contacts the puck while its
        # swing is still in the acceleration ramp. Push a small cumulative +y
        # offset so the mallet is already travelling at v_hit at contact.
        mvy = 0.0
        if self.p_mal_prev is not None:
            mvy = float(p_mal[1] - self.p_mal_prev[1]) / 0.04
        self.p_mal_prev = p_mal.copy()
        if self.v_hit > 0.0 and 0.0 < ttc < 0.55:
            self.uy = float(np.clip(self.uy + self.kv * (self.v_hit - mvy) * 0.04,
                                    -0.02, self.cap_y))
        else:
            self.uy *= 0.8
        if abs(self.u) < 1e-4 and abs(self.uy) < 1e-4:
            return None
        # keep the mallet on the table: +3 cm of x costs +1.2 cm of z if left
        # alone, which lifts the mallet over the puck. Loop gain is kept low --
        # the position servo answers a 1 cm z command with ~1.5 cm of motion, so
        # anything above ~0.6 oscillates between -2 mm and +16 mm.
        z_meas = float(p_mal[2])
        self.z_f = z_meas if self.z_f is None else 0.5 * self.z_f + 0.5 * z_meas
        z_err = self.z_f - self.z_ref
        uz = (0.0 if abs(z_err) < 0.002 else
              float(np.clip(-self.z_gain * z_err, -self.z_cap, self.z_cap)))
        extra = self.pinv() @ np.array([self.u, self.uy, uz])
        self.log.append({"puck_y": round(float(p[1]), 3), "ttc": round(float(ttc), 3),
                         "x_now": round(x_now, 4), "x_des": round(x_des, 4),
                         "u": round(self.u, 4), "uy": round(self.uy, 4),
                         "mvy": round(mvy, 3), "uz": round(uz, 4),
                         "dq": [round(float(v), 4) for v in extra]})
        self.last_extra = extra.astype(np.float32)
        return self.last_extra


def joint_state(task):
    # 7 values: 6 joint angles + gripper, exactly the dataset's observation.state
    return np.asarray(task.robot.get_right_arm_jointState(), dtype=np.float32)


# Observation camera: straight-down over OUR half -- MUST match
# duel_collect_top.py bit-for-bit (position, target, fov, resolution) or the
# evaluation is a domain shift the model has never seen.
TOP_CAM_POS = np.array([0.0, 0.00, 2.064])
TOP_CAM_TGT = np.array([0.0, 0.06, 0.74])
TOP_CAM_FOVY = 0.80
TOP_W, TOP_H = 240, 240


def add_top_camera(task):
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


def grab_views(task):
    wrist = np.asarray(task.get_obs()["observation"]["right_camera"]["rgb"], np.uint8)
    cam = getattr(task, "_top_cam", None)
    if cam is None:
        o = task.get_obs()["observation"]
        return np.asarray(o["head_camera"]["rgb"], np.uint8), wrist
    task.scene.update_render()
    cam.take_picture()
    head = (np.clip(cam.get_picture("Color")[..., :3], 0.0, 1.0) * 255).astype(np.uint8)
    return head, wrist


def world_view(task):
    try:
        task.cameras.world_camera1.take_picture()
        w = np.asarray(task.cameras.world_camera1.get_picture("Color"), np.float32)
        if w.max() <= 1.01:
            w = w * 255.0
        return w[..., :3].astype(np.uint8)
    except Exception:
        return None


# ---------------------------------------------------------------- episode
def run_episode(task, client, seed, steps, replan, video_path=None, lateral=0.0,
                lat_cap=0.05, lat_freeze=0.0, lat_hit_v=0.0, lat_kv=1.0,
                lat_cap_y=0.10, lat_z_gain=0.45, lat_z_cap=0.010):
    assist = None
    if lateral > 0:
        assist = LateralAssist(task, gain=lateral, cap=lat_cap, freeze=lat_freeze,
                               v_hit=lat_hit_v, kv=lat_kv, cap_y=lat_cap_y,
                               z_gain=lat_z_gain, z_cap=lat_z_cap)
        assist.calibrate()          # must run before the puck is launched
    inc = serve(task)
    q_prev = joint_state(task)[:6]
    queue = []
    prev_head = None
    frames = []
    traj = []
    contact_at = None
    infer_times = []
    t0 = time.time()

    for frame in range(steps):
        head, wrist = grab_views(task)

        if not queue:
            stack = np.stack([head if prev_head is None else prev_head, head]).astype(np.uint8)
            obs = {
                "observation/state": joint_state(task),
                "observation/image": stack,
                "observation/wrist_image": wrist,
                "prompt": INSTRUCTION,
            }
            out = client.infer(obs)
            infer_times.append(float(out.get("infer_s", 0.0)))
            chunk = np.asarray(out["actions"], dtype=np.float32)
            queue = [chunk[i] for i in range(min(replan, chunk.shape[0]))]

        prev_head = head
        action = queue.pop(0)
        extra = assist.update(action) if assist is not None else None
        q_prev = push_action(task, action, q_prev, extra)

        p = np.asarray(task.puck.pose.p, np.float64)
        v = np.asarray(task.puck_physics.linear_velocity, np.float64)
        mp = np.asarray(task.mallet.get_pose().p, np.float64)
        mv = np.asarray(task.mallet_physics.linear_velocity, np.float64)
        traj.append([int(frame), float(p[0]), float(p[1]), float(v[0]), float(v[1]),
                     float(mp[0]), float(mp[1]), float(mp[2]),
                     float(mv[0]), float(mv[1]), float(mv[2]),
                     float(assist.u if assist is not None else 0.0)])
        if task.shot_contact and contact_at is None:
            contact_at = frame
        if video_path is not None and frame % 2 == 0:
            w = world_view(task)
            frames.append((head, w))

        if task.goal_scored or task.conceded:
            break

    if video_path is not None and frames:
        try:
            import imageio.v2 as iio
            rows = []
            for head, w in frames:
                if w is not None:
                    h = w.shape[0]
                    if head.shape[0] != h:
                        import cv2
                        head = cv2.resize(head, (int(head.shape[1] * h / head.shape[0]), h))
                    rows.append(np.concatenate([head, w], axis=1))
                else:
                    rows.append(head)
            iio.mimsave(video_path, rows, fps=12, macro_block_size=1)
        except Exception as e:
            print("  video failed: %s" % e, flush=True)

    end = np.asarray(task.puck.pose.p, np.float64)
    return dict(seed=seed, contact=bool(task.shot_contact), scored=bool(task.goal_scored),
                conceded=bool(task.conceded), contact_frame=contact_at,
                contact_pos=(None if task.contact_position is None
                             else [float(x) for x in task.contact_position]),
                end=[float(end[0]), float(end[1])], frames_run=len(traj),
                infer_s=round(time.time() - t0, 1),
                infer_ms=(round(1000 * float(np.mean(infer_times)), 1) if infer_times else None),
                serve={"speed": float(inc.get("speed_m_s", 0.0)),
                       "angle": float(inc.get("approach_angle_deg", 0.0))},
                lat_log=(assist.log if assist is not None else None),
                traj=traj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--seed", type=int, default=60000)
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--steps", type=int, default=110)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--tag", default="pi05")
    ap.add_argument("--out", default="/dev/shm/fw/rollout")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--lateral", type=float, default=0.0,
                    help="gain of the x-alignment servo (0 = off)")
    ap.add_argument("--lat-cap", type=float, default=0.05,
                    help="max mallet x shift in metres")
    ap.add_argument("--lat-freeze", type=float, default=0.0,
                    help="freeze the x bias once ttc drops below this (s)")
    ap.add_argument("--lat-hit-v", type=float, default=0.0,
                    help="target mallet forward speed at contact (m/s, 0=off)")
    ap.add_argument("--lat-kv", type=float, default=1.0,
                    help="integrator gain for the forward-speed servo")
    ap.add_argument("--lat-cap-y", type=float, default=0.10,
                    help="max cumulative forward offset (m)")
    ap.add_argument("--lat-z-gain", type=float, default=0.45,
                    help="gain of the mallet-height hold")
    ap.add_argument("--lat-z-cap", type=float, default=0.010,
                    help="max height-correction offset (m)")
    args = ap.parse_args()

    out_dir = Path(args.out) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    client = PolicyClient(args.host, args.port)

    if args.probe:
        task = build_env(args.seed)
        serve(task)
        head, wrist = grab_views(task)
        q = joint_state(task)
        print("head", head.shape, head.dtype, "wrist", wrist.shape, wrist.dtype, flush=True)
        print("joint_state", np.round(q, 4), flush=True)
        obs = {
            "observation/state": q,
            "observation/image": np.stack([head, head]).astype(np.uint8),
            "observation/wrist_image": wrist,
            "prompt": INSTRUCTION,
        }
        t = time.time()
        out = client.infer(obs)
        print("chunk", np.asarray(out["actions"]).shape, "first", np.round(np.asarray(out["actions"])[0], 4), flush=True)
        print("roundtrip_s %.3f  server_s %.3f" % (time.time() - t, out.get("infer_s", -1)), flush=True)
        print("PROBE_OK", flush=True)
        return

    rows = []
    for e in range(args.episodes):
        seed = args.seed + e
        task = build_env(seed)
        vp = str(out_dir / ("seed_%d.mp4" % seed)) if args.video else None
        r = run_episode(task, client, seed, args.steps, args.replan, vp,
                        lateral=args.lateral, lat_cap=args.lat_cap,
                        lat_freeze=args.lat_freeze, lat_hit_v=args.lat_hit_v,
                        lat_kv=args.lat_kv, lat_cap_y=args.lat_cap_y,
                        lat_z_gain=args.lat_z_gain, lat_z_cap=args.lat_z_cap)
        rows.append({k: v for k, v in r.items() if k != "traj"})
        (out_dir / ("seed_%d.json" % seed)).write_text(json.dumps(r, indent=1))
        print("seed %d: contact=%s scored=%s conceded=%s contact_frame=%s end=(%.2f,%.2f) frames=%d infer=%.0fms %.1fs" %
              (seed, r["contact"], r["scored"], r["conceded"], r["contact_frame"],
               r["end"][0], r["end"][1], r["frames_run"], r["infer_ms"] or -1, r["infer_s"]), flush=True)

    n = len(rows)
    print("=== contact %d/%d  scored %d/%d  conceded %d/%d ===" %
          (sum(r["contact"] for r in rows), n, sum(r["scored"] for r in rows), n,
           sum(r["conceded"] for r in rows), n), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
