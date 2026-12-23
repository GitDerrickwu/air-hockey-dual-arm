#!/usr/bin/env python3
"""One episode per incoming-ball case, each with a video.

The point is review: every situation the policy must handle gets its own clip,
so it is possible to check by eye that (a) the case really happens, and (b) the
expert's demonstration in it is sane.  Cases are constructed directly (spawn +
velocity) instead of waiting for them to occur naturally, so each clip is
reproducible.

Cases
  01_serve            normal opening ball, aimed into our zone
  02_return           a normal opponent return, mid speed
  03_slow             crawling ball, 0.15 m/s
  04_bank_side        banked off the side wall before entering our zone
  05_rebound_behind   already past us, bounced off the near wall, coming back
  06_far_wall         beat the far wall outside the goal and came back

usage:
    python collect_cases.py --out /dev/shm/fw/cases --video-dir /dev/shm/fw/cases/vid
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

PKG = "/data/<USER>/robotwin_env/AUBO_i5H_AirHockey_pkg/AUBO_i5H_AirHockey"
SMALLNET = "/data/<USER>/smallnet_v3"
os.chdir(PKG)
sys.path.insert(0, PKG)
sys.path.insert(0, SMALLNET)
sys.path.insert(0, "/data1/<USER>")

import numpy as np
import sapien
import s1_common as S1
from return_zone import Zone

FPS = 12
SUB_PER_FRAME = 20          # 250 Hz physics -> 12.5 fps capture

CASES = [
    dict(name="01_serve", spawn=(0.05, 1.00), vel=(None, None),
         aim=(-0.02, -0.24), speed=0.55, note="opening serve into our zone"),
    dict(name="02_return", spawn=(0.16, 1.15), vel=(None, None),
         aim=(-0.10, -0.28), speed=0.62, note="normal opponent return"),
    dict(name="03_slow", spawn=(-0.10, 1.05), vel=(None, None),
         aim=(0.02, -0.26), speed=0.15, note="crawling ball"),
    dict(name="04_bank_side", spawn=(0.30, 0.95), vel=(None, None),
         aim=(0.47, 0.42), speed=0.55, note="banked off the side wall"),
    dict(name="05_rebound_behind", spawn=(0.10, 0.55), vel=(0.02, -0.45),
         aim=None, speed=None, wait=12.0,
         note="came back after bouncing behind us -- the rebound we must still return"),
    dict(name="06_far_wall", spawn=(0.22, 1.20), vel=(None, None),
         aim=(0.40, 1.60), speed=0.60, note="beat the far wall outside the goal"),
]


class Abort(Exception):
    pass


def build_env(seed):
    args = S1.load_args(Path(PKG), os.path.join(PKG, "task_config"))
    from envs import air_hockey as task_module
    task = task_module.air_hockey()
    task.setup_demo(now_ep_num=0, seed=seed, **args)
    task.launched = False
    return task


def grab(task):
    obs = task.get_obs()["observation"]
    head = np.asarray(obs["head_camera"]["rgb"], np.uint8)
    wrist = np.asarray(obs["right_camera"]["rgb"], np.uint8)
    h = min(head.shape[0], wrist.shape[0])
    return np.concatenate([head[:h], wrist[:h]], axis=1)


def puck(task):
    p = np.asarray(task.puck.pose.p, float)
    v = np.asarray(task.puck_physics.linear_velocity, float)
    return p, v


def place(task, x, y, vx, vy):
    z = float(task.surface_z + task.PUCK_HALF_HEIGHT + 0.0005)
    task.puck.set_pose(sapien.Pose(np.array([x, y, z], np.float32),
                                   np.array([1.0, 0.0, 0.0, 0.0], np.float32)))
    task.puck_physics.set_linear_velocity(np.array([vx, vy, 0.0], np.float32))
    task.puck_physics.set_angular_velocity([0.0, 0.0, 0.0])
    task.shot_contact = False
    task.contact_position = None
    task.goal_scored = False
    task.conceded = False
    task.launched = True


def home_pose(task, n=400):
    q = np.asarray(task.robot.get_right_arm_jointState()[:6], float)
    for _ in range(n):
        task.robot.set_arm_joints(q.astype(np.float32), np.zeros(6, np.float32), "right")
        task.scene.step()
        task._after_step()
    return q


def run_case(task, case, zone, video_path, max_pre_s=17.0, max_post_s=4.0):
    home6 = home_pose(task, 400)
    sx, sy = case["spawn"]
    if case["vel"][0] is not None:
        vx, vy = case["vel"]
    else:
        ax, ay = case["aim"]
        d = np.array([ax - sx, ay - sy, 0.0], float)
        d /= np.linalg.norm(d)
        vx, vy = float(d[0] * case["speed"]), float(d[1] * case["speed"])
    place(task, sx, sy, vx, vy)

    frames = []
    tick = [0]
    log = {"case": case["name"], "note": case["note"],
           "spawn": [sx, sy], "vel": [round(vx, 3), round(vy, 3)]}

    orig = task._advance

    def adv(count, _o=orig):
        r = _o(count)
        tick[0] += 1
        if tick[0] % SUB_PER_FRAME == 0:
            frames.append(grab(task))
        return r

    task._advance = adv
    try:
        # ---- wait for the right moment, capturing the approach
        dt = float(task.scene.get_timestep())
        t = 0.0
        ready = False
        while t < max_pre_s:
            task._advance(1)
            t += dt
            p, v = puck(task)
            if v[1] < -0.03 and zone.on_table(float(p[0]), float(p[1])):
                ttc = (-0.075 - float(p[1])) / float(v[1])
                if 0.6 <= ttc <= 6.0:
                    ready = True
                    break
            if p[1] < -0.49 or float(np.linalg.norm(v)) < 0.02:
                break
        log["reached_strike_zone"] = bool(ready)
        log["t_to_shot"] = round(t, 2)

        if ready:
            p, v = puck(task)
            task.incoming = {"position": [float(p[0]), float(p[1]), float(p[2])],
                             "velocity": [float(v[0]), float(v[1]), 0.0],
                             "speed_m_s": float(np.linalg.norm(v[:2])),
                             "approach_angle_deg": 0.0, "yaw_rad": 0.0,
                             "spin_rad_s": 0.0}
            task.launched = False
            task.phase = "incoming"
            task.plan_success = True
            task.shot_contact = False
            task.goal_scored = False
            task.conceded = False
            shot = {"contact": False, "cross": None}

            def adv2(count, _o=orig):
                r = _o(count)
                tick[0] += 1
                if tick[0] % SUB_PER_FRAME == 0:
                    frames.append(grab(task))
                q, w = puck(task)
                if task.shot_contact:
                    shot["contact"] = True
                if shot["contact"] and shot["cross"] is None and q[1] > 0.05:
                    shot["cross"] = round(float(np.linalg.norm(w[:2])), 3)
                if shot["contact"] and (q[1] > 0.05 or 1.51 < q[1] < 1.70):
                    raise Abort()
                return r

            task._advance = adv2
            try:
                task.play_once()
            except Abort:
                pass
            except Exception as exc:
                log["error"] = "%s: %s" % (type(exc).__name__, exc)
            finally:
                task._advance = adv
            log["contact"] = bool(shot["contact"])
            log["cross_speed"] = shot["cross"]

        # ---- let it play out a little
        t2 = 0.0
        while t2 < max_post_s:
            task._advance(1)
            t2 += dt
            p, v = puck(task)
            if float(np.linalg.norm(v)) < 0.03 or abs(float(p[0])) > 0.56 \
                    or float(p[1]) < -0.56 or float(p[1]) > 1.8:
                break
        p, v = puck(task)
        log["ball_end"] = [round(float(p[0]), 3), round(float(p[1]), 3)]
    finally:
        task._advance = orig

    if frames:
        # encode with ffmpeg from PNGs: no dependency on imageio-ffmpeg
        try:
            from PIL import Image as _Img
            import shutil
            import subprocess
            tmp = video_path.replace(".mp4", "_frames")
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp, exist_ok=True)
            for i, f in enumerate(frames):
                _Img.fromarray(f).save(os.path.join(tmp, "%04d.png" % i))
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                   "-i", os.path.join(tmp, "%04d.png"),
                   "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "22", video_path]
            subprocess.run(cmd, check=True)
            shutil.rmtree(tmp, ignore_errors=True)
            log["video"] = video_path
            log["video_frames"] = len(frames)
        except Exception as exc:
            log["video_error"] = "%s: %s" % (type(exc).__name__, exc)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=60000)
    ap.add_argument("--out", default="/dev/shm/fw/cases")
    ap.add_argument("--only", default="", help="comma separated case names")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    zone = Zone()
    task = build_env(args.seed)
    wanted = [c.strip() for c in args.only.split(",") if c.strip()]
    logs = []
    for case in CASES:
        if wanted and case["name"] not in wanted:
            continue
        print("== %s (%s)" % (case["name"], case["note"]), flush=True)
        vid = os.path.join(args.out, "%s.mp4" % case["name"])
        log = run_case(task, case, zone, vid, max_pre_s=case.get("wait", 17.0))
        logs.append(log)
        print("   reached=%s contact=%s cross_speed=%s end=%s frames=%s"
              % (log.get("reached_strike_zone"), log.get("contact"),
                 log.get("cross_speed"), log.get("ball_end"), log.get("video_frames")),
              flush=True)
    with open(os.path.join(args.out, "cases.json"), "w") as fh:
        json.dump(logs, fh, indent=1)
    print("done -> %s" % args.out)


if __name__ == "__main__":
    main()
