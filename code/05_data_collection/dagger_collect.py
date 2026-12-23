#!/usr/bin/env python3
"""DAgger data collection for single-arm air hockey (Cleo-style on-policy correction).

  1. Student (pi0.5) plays the serve up to a handover time-to-contact.
  2. Expert (v8 play_once geometry) takes over FROM THE STUDENT'S CURRENT state
     -- current puck pos/vel and current mallet/joint pose -- and executes a
     correctly-aligned stroke.
  3. Record 25 Hz frames in EXACTLY the schema pi0.5 was trained on:
       observation/image           = [cam_high(t-1), cam_high(t)]   (2,240,320,3)
       observation/wrist_image     = cam_right_wrist(t)
       observation/state           = 6 joint angles + gripper(0.3)
       action                      = joint target issued over the next 40 ms + gripper

Frames before handover are labelled by the student; frames from handover on are
labelled by the expert command (what the servo actually chases). Only expert
labelled frames (tag=1) are meant for the DAgger fine-tune set.

usage (robotwin env python, policy server already up):
  python dagger_collect.py --port 8777 --tag d1 --seeds 60000,60001 --handover 0.55
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import sapien
import transforms3d as t3d

PKG = "/data/<USER>/robotwin_env/AUBO_i5H_AirHockey_pkg/AUBO_i5H_AirHockey"
SMALLNET = "/data/<USER>/smallnet_v3"
os.chdir(PKG)
sys.path.insert(0, PKG)
sys.path.insert(0, SMALLNET)

import pi05_rollout_single as R

SUB = R.SUB
HZ = R.HZ
GRIPPER = R.GRIPPER
HIT_Y = -0.075
INSTRUCTION = R.INSTRUCTION


def expert_takeover(task):
    """Lifted from air_hockey.play_once(), started from the CURRENT state.

    Installs a tap that samples (state, issued joint cmd) at every 250 Hz
    substep while the expert positioning + stroke paths execute. Returns the
    sampled streams and the stroke geometry.
    """
    tap = R_expert_tap(task)
    tap.install()
    geo = None
    try:
        p = task.puck.pose.p.copy()
        velocity = task.puck_physics.linear_velocity.copy()
        if float(velocity[1]) >= -0.02:
            geo = {"ok": False, "why": "puck_not_incoming"}
        else:
            arrival = (HIT_Y - p[1]) / velocity[1]
            intercept = p + velocity * arrival
            intercept[2] = task.surface_z + task.MALLET_HALF_HEIGHT + 0.001
            aim_x = task.embodiment_config.get("aim_x", 0.04)
            toward_goal = np.array([aim_x - intercept[0], task.far_end - intercept[1], 0.0])
            toward_goal /= np.linalg.norm(toward_goal)
            desired = toward_goal * task.embodiment_config.get("return_speed_m_s", 1.15)
            normal = desired - velocity
            normal[2] = 0.0
            normal /= np.linalg.norm(normal)
            mallet_yaw = t3d.euler.quat2euler(task.mallet.pose.q)[2]
            angle = math.atan2(normal[1], normal[0])
            face_step = math.tau / 16
            face = round((angle - mallet_yaw) / face_step - 0.5)
            delta_yaw = angle - (mallet_yaw + (face + 0.5) * face_step)
            delta_yaw = (delta_yaw + math.pi) % math.tau - math.pi
            task.tool_quat = t3d.quaternions.qmult(
                t3d.euler.euler2quat(0, 0, delta_yaw),
                task.robot.right_ee.child_link.entity.pose.q).tolist()
            radius = task.MALLET_RADIUS * math.cos(math.pi / 16) + task.PUCK_RADIUS
            start = intercept - (radius + 0.05) * normal
            offset = np.asarray(task.robot.get_right_ee_pose()[:3]) - task.mallet.pose.p
            task.phase = "dagger_positioning"
            path = task._cartesian_path(start + offset)
            if task.need_plan:
                path = task._resample_path(path, 3)
                task.right_joint_path[-1] = copy.deepcopy(path)
            task._execute_path(path)
            velocity = task.puck_physics.linear_velocity.copy()
            offset = np.asarray(task.robot.get_right_ee_pose()[:3]) - task.mallet.pose.p
            finish = start + normal * 0.10
            stroke = task._cartesian_path(finish + offset)
            if task.need_plan:
                required_speed = float(np.dot(velocity, normal) +
                                       np.linalg.norm(desired - velocity) / 1.25)
                contact_center, peak_time = task._retime_stroke(
                    stroke, normal, max(0.55, required_speed))
            else:
                points = task._mallet_path(stroke)
                peak = int(np.argmax(np.gradient(points @ normal, task.scene.get_timestep())))
                contact_center, peak_time = points[peak], peak * task.scene.get_timestep()
            target_y = contact_center[1] + radius * normal[1]
            task.phase = "dagger_tracking"
            for _ in range(1500):
                pp, vv = task.puck.pose.p, task.puck_physics.linear_velocity
                if vv[1] >= -0.02 or task.conceded:
                    break
                ttc = float((target_y - pp[1]) / vv[1])
                if ttc <= peak_time + 0.015:
                    break
                task._advance(1)
            task.phase = "dagger_stroke"
            task._execute_path(stroke)
            geo = {"ok": True, "n": [float(x) for x in normal],
                   "peak_time": float(peak_time), "aim_x": float(aim_x),
                   "intercept": [float(x) for x in intercept]}
    finally:
        tap.restore()
    return tap, geo


class R_expert_tap:
    """Samples 250 Hz (state, issued cmd) around the expert paths."""
    def __init__(self, task):
        self.task = task
        self.real_tda = task.take_dense_action
        self.inner_scene = task.scene
        self.cur = None
        self.ptr = 0
        self.cmd = []
        self.qall = []           # measured joint state at every 250 Hz substep
        self.views = []          # (head, wrist) grabbed every SUB substeps
        self.tick_n = 0
        self.installed = False

    def install(self):
        tap = self
        task = self.task

        def tda(payload, save_freq=-1):
            pos = (payload.get("right_arm") or {}).get("position")
            if pos is not None and len(pos) > 0:
                tap.cur = np.asarray(pos, float)
                tap.ptr = 0
            return tap.real_tda(payload, save_freq=save_freq)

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
                task._after_step()

        task.take_dense_action = tda
        task.scene = Proxy(task.scene)
        self.installed = True

    def restore(self):
        self.task.take_dense_action = self.real_tda
        self.task.scene = self.inner_scene
        self.installed = False

    def _sample(self):
        t = self.task
        q = np.asarray(t.robot.get_right_arm_jointState()[:6], float)
        if self.cur is not None and self.ptr < len(self.cur):
            cmd = self.cur[self.ptr]
        else:
            cmd = q
        self.cmd.append(cmd.copy())
        self.qall.append(q.copy())
        self.tick_n += 1
        if self.tick_n % SUB == 0:
            head, wrist = grab(t)
            self.views.append((head, wrist))
        if self.cur is not None:
            self.ptr += 1
            if self.ptr >= len(self.cur):
                self.cur = None
                self.ptr = 0


def grab(task):
    o = task.get_obs()["observation"]
    return (np.asarray(o["head_camera"]["rgb"], np.uint8),
            np.asarray(o["right_camera"]["rgb"], np.uint8))


def run_episode(task, client, seed, args):
    R.serve(task)
    q_prev = np.asarray(task.robot.get_right_arm_jointState()[:6], float)
    queue = []
    prev_head = None
    rec = []                 # dict(image2,wrist,state,action,tag)
    infer_times = []
    handovered = False
    info = {"seed": seed, "handover": False, "expert": None}
    frames_run = 0

    for frame in range(args.steps):
        head, wrist = grab(task)
        stack = np.stack([head if prev_head is None else prev_head, head]).astype(np.uint8)
        state = R.joint_state(task)
        p = np.asarray(task.puck.pose.p, float)
        v = np.asarray(task.puck_physics.linear_velocity, float)
        ttc = ((-0.075) - float(p[1])) / float(v[1]) if float(v[1]) < -1e-4 else 9.9

        if not handovered and ttc <= args.handover and float(p[1]) > -0.30:
            # student frame about to be overridden -> hand over now
            tap, ex = expert_takeover(task)
            info["handover"] = True
            info["expert"] = ex
            info["handover_frame"] = frame
            info["handover_ttc"] = float(ttc)
            info["handover_puck"] = [float(x) for x in p]
            info["handover_state"] = [float(x) for x in state]
            handovered = True
            prev_head = head

            # expert 250 Hz cmd stream -> 25 Hz action frames, with the camera
            # captured at handover held constant (probe-grade alignment).
            n = len(tap.cmd)
            n_view = len(tap.views)
            prev_h = head
            for j in range(n_view):
                vh, vw = tap.views[j]
                s = min((j + 1) * SUB - 1, n - 1)
                cmd = np.asarray(tap.cmd[s], float)
                # state = measured joints at the same 25 Hz instant the camera
                # was grabbed (sapien render happens right after step s).
                q_s = np.asarray(tap.qall[s], float)
                st = np.concatenate([q_s, [GRIPPER]]).astype(np.float32)
                act = np.concatenate([cmd[:6], [GRIPPER]]).astype(np.float32)
                img2 = np.stack([prev_h, vh]).astype(np.uint8)
                rec.append({"image": img2, "wrist": vw.copy(),
                            "state": st, "action": act, "tag": 1})
                prev_h = vh
            q_prev = np.asarray(task.robot.get_right_arm_jointState()[:6], float)
            queue = []
            # Expert has executed the full stroke; the puck is now travelling
            # to the far goal. Stop the episode here: further student control
            # would only add off-policy noise to the DAgger set.
            info["expert_frames"] = n_view
            break

        if not queue:
            obs = {"observation/state": state, "observation/image": stack,
                   "observation/wrist_image": wrist, "prompt": INSTRUCTION}
            out = client.infer(obs)
            infer_times.append(float(out.get("infer_s", 0.0)))
            chunk = np.asarray(out["actions"], dtype=np.float32)
            queue = [chunk[i] for i in range(min(args.replan, chunk.shape[0]))]

        action = queue.pop(0)
        q_prev = R.push_action(task, action, q_prev)
        frames_run += 1

        # label this student frame by the action issued over the next 40 ms
        nxt = queue[0] if queue else action
        act = np.concatenate([np.asarray(nxt[:6], float), [GRIPPER]]).astype(np.float32)
        rec.append({"image": stack.copy(), "wrist": wrist.copy(),
                    "state": state.copy(), "action": act, "tag": 0})
        prev_head = head

        if task.goal_scored or task.conceded:
            break

    p = np.asarray(task.puck.pose.p, float)
    info.update(contact=bool(getattr(task, "shot_contact", False)),
                scored=bool(getattr(task, "goal_scored", False)),
                conceded=bool(getattr(task, "conceded", False)),
                end=[float(p[0]), float(p[1])],
                frames=len(rec), student_frames=frames_run,
                infer_ms=(round(1000 * float(np.mean(infer_times)), 1) if infer_times else None))
    return info, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--tag", default="dprobe")
    ap.add_argument("--seeds", default="60000,60001,60002")
    ap.add_argument("--steps", type=int, default=110)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--handover", type=float, default=0.55)
    ap.add_argument("--save-frames", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    out = Path("/dev/shm/fw/dagger") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    client = R.PolicyClient("127.0.0.1", args.port)
    rows = []
    for seed in seeds:
        task = R.build_env(seed)
        rec = []
        try:
            info, rec = run_episode(task, client, seed, args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            info = {"seed": seed, "error": "%s:%s" % (type(e).__name__, str(e)[:160])}
        finally:
            try:
                task.close_env(clear_cache=True)
            except Exception:
                pass
        rows.append(info)
        if args.save_frames and rec:
            np.savez_compressed(
                out / ("seed_%d.npz" % seed),
                image=np.stack([r["image"] for r in rec]),
                wrist=np.stack([r["wrist"] for r in rec]),
                state=np.stack([r["state"] for r in rec]).astype(np.float32),
                action=np.stack([r["action"] for r in rec]).astype(np.float32),
                tag=np.array([r["tag"] for r in rec], np.int8),
                seed=seed)
        print("dagger seed %d: %s" % (seed, json.dumps(info)), flush=True)

    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    print("=== dagger done: %d eps ===" % len(rows), flush=True)


if __name__ == "__main__":
    main()
