#!/usr/bin/env python3
"""Synthetic air-hockey demonstrations: analytic puck path + reversed strike.

Pipeline per sample (all inside the REAL Sapien scene, so images match eval):
  1. analytic puck trajectory (straight / wall bounces / slow drift), from a
     scripted start state; no random physics is used to *author* the path.
  2. choose a strike time/point; reverse the measured contact law
     v_out = v_in + KAPPA*(v_m.n - v_in.n)*n  to get the required mallet speed
     and the 16-gon facet normal (INRADIUS offset, FACE_STEP quantization).
  3. IK via plan_to_ee -> joint path; wrist yaw set once, held flat (roll=0),
     settled 0.26 s before measuring the facet again.
  4. kinematic replay: set puck pose from the analytic path, drive the real arm
     with set_arm_joints at 250 Hz, render top-down frames at 25 Hz.
  5. physics validation: re-run the same command stream with the puck FREE;
     measure actual v_out / normal error / mallet height; reject if off.

usage: python synth_demo.py --n 1 --out /dev/shm/fw/synth_probe
"""
import argparse
import json
import math
import os
import sys

OUR_ARGV = list(sys.argv)
sys.argv = ["synth_demo.py", "1"]
sys.path.insert(0, "/data1/<USER>")
import numpy as np
import sapien
import transforms3d as t3d

import duel_v9_mpc as V9
import calib_chain as CC

# calib_chain inserts a different AUBO package at sys.path[0]; the duel env
# must win when build_duel does `from envs import air_hockey_duel`.
sys.path.insert(0, V9.PKG)
os.chdir(V9.PKG)
sys.argv = OUR_ARGV

# measured engine constants (see project memory)
KAPPA = 1.215
WALL_X = 0.428
BOARD_E = 0.434
BOARD_F = 0.893
FRICTION = 0.004
PUCK_R = 0.03
MALLET_R = 0.05
MALLET_HH = 0.01
FACE_STEP = math.tau / 16.0
INRADIUS = math.cos(math.pi / 16.0)
GOAL_Y = 1.575

CAM_POS = np.array([0.0, 0.00, 2.064])
CAM_TGT = np.array([0.0, 0.06, 0.74])
W, H = 240, 240
HZ = 25
SUB = 10                      # 250 Hz sim steps per 25 Hz frame
VID_W, VID_H = 480, 480


def add_cam(task):
    cam = task.scene.add_camera("synth_top", W, H, 0.80, 0.05, 20.0)
    pos = CAM_POS.copy()
    fwd = CAM_TGT - pos
    fwd /= np.linalg.norm(fwd)
    lft = np.cross(np.array([0.0, 0.0, 1.0]), fwd)
    lft /= np.linalg.norm(lft)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = fwd, lft, np.cross(fwd, lft), pos
    cam.entity.set_pose(sapien.Pose(m))
    task._top_cam = cam
    return cam


def render(task):
    task.scene.update_render()
    task._top_cam.take_picture()
    im = np.clip(task._top_cam.get_picture("Color")[..., :3], 0, 1)
    return (im * 255).astype(np.uint8)


def put_puck(task, p, v):
    task.puck.set_pose(sapien.Pose(np.asarray(p, np.float32), np.array([1., 0, 0, 0], np.float32)))
    task.puck_physics.set_linear_velocity(np.asarray(v, np.float32))
    task.puck_physics.set_angular_velocity(np.zeros(3, np.float32))


def hold(task, q, n):
    for _ in range(n):
        task.robot.set_arm_joints(np.asarray(q, np.float32), np.zeros(6, np.float32), "right")
        task._step()


def mallet_p(task):
    return np.asarray(task.mallets['right'].pose.p, float)


def mallet_q(task):
    return np.asarray(task.mallets['right'].pose.q, float)


def analytic_path(p0, v0, t_hit, dt, total_t):
    """Straight-line + board reflection path, sampled at `dt`."""
    n = int(total_t / dt) + 1
    p = np.zeros((n, 2))
    v = np.zeros((n, 2))
    x, y = float(p0[0]), float(p0[1])
    vx, vy = float(v0[0]), float(v0[1])
    for i in range(n):
        p[i] = (x, y)
        v[i] = (vx, vy)
        # integrate (sub-step the wall crossing so reflection is exact)
        for _ in range(8):
            nx, ny = x + vx * dt / 8, y + vy * dt / 8
            if abs(nx) > WALL_X - PUCK_R:
                xb = np.sign(nx) * (WALL_X - PUCK_R)
                vx = -BOARD_E * vx
                vy = BOARD_F * vy
                x, y = xb, ny
            else:
                x, y = nx, ny
        sp = math.hypot(vx, vy)
        if sp > 0:
            f = max(0.0, sp - FRICTION * dt) / sp
            vx, vy = vx * f, vy * f
    return p, v


def reverse_strike(p_in, v_in, aim):
    """Return (mallet center at contact, facet normal, required mallet velocity).

    Contact law  v_out = v_in + KAPPA*(v_m.n - v_in.n)*n.
    We choose n aligned with `aim` (the desired outgoing direction), quantize it
    to the nearest 16-gon facet, then solve for the needed normal speed.
    """
    aim = np.asarray(aim, float)
    aim /= np.linalg.norm(aim)
    n = aim.copy()
    n[2] = 0.0
    n /= np.linalg.norm(n)
    # quantize n to the facet whose OUTWARD normal is closest (facet normals at
    # (k+0.5)*FACE_STEP; INRADIUS is the facet-plane distance from the center)
    ang = math.atan2(n[1], n[0])
    k = round(ang / FACE_STEP - 0.5)
    fang = (k + 0.5) * FACE_STEP
    n = np.array([math.cos(fang), math.sin(fang), 0.0])
    # desired out speed: keep it gentle like the reference video (~0.75 m/s)
    speed_out = 0.75
    v_out = n * speed_out
    vn_in = float(np.dot(v_in[:2], n[:2]))
    vn_out = float(np.dot(v_out[:2], n[:2]))
    vm_n = vn_in + (vn_out - vn_in) / KAPPA
    # mallet center sits behind the puck along -n by the two radii (facet plane
    # uses INRADIUS for the flat face)
    c = p_in - n * (PUCK_R + MALLET_R * INRADIUS)
    c[2] = 0.0
    return c, n, vm_n, v_out, fang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--out", default="/dev/shm/fw/synth_probe")
    ap.add_argument("--seed", type=int, default=30000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    task = V9.build_duel(args.seed)
    add_cam(task)
    CC.hold(task, CC.joint_q(task), 300)
    home6 = CC.joint_q(task)
    z_strike = float(task.surface_z + task.MALLET_HALF_HEIGHT + 0.001)
    task.return_speed = 0.75

    # one straight incoming ball from the far half toward our strike line
    p0 = np.array([0.02, 0.95, task.surface_z + task.PUCK_RADIUS + 0.0005])
    v0 = np.array([0.0, -0.55, 0.0])
    total_t = 2.0
    dt = 1.0 / HZ / SUB
    px, pv = analytic_path(p0, v0, 1.0, dt, total_t)
    # strike when the puck crosses y = -0.05
    hit_i = int(np.argmin(np.abs(px[:, 1] + 0.05)))
    p_hit = np.array([px[hit_i, 0], px[hit_i, 1], p0[2]])
    v_hit = np.array([pv[hit_i, 0], pv[hit_i, 1], 0.0])
    aim = np.array([0.0, 1.0, 0.0])            # shoot straight at the far goal
    c, n, vm_n, v_out, fang = reverse_strike(p_hit, v_hit, aim)

    # Orient the mallet flat with the facet normal pointing along `fang`.
    # body_yaw() reads the flattest body axis (no gimbal lock), so we rotate the
    # existing quaternion about world z by the required delta -- roll stays 0.
    dq = fang - V9.body_yaw(mallet_q(task))
    mq = t3d.quaternions.qmult(t3d.euler.euler2quat(0, 0, dq), mallet_q(task))
    mt = np.array([c[0], c[1], z_strike])
    try:
        # task._plan takes the world pose of the MALLET (not the endlink).
        path = task._plan('right', mt, mq)
        ok, msg = True, ''
    except RuntimeError as exc:
        ok, msg, path = False, str(exc), None
    print("plan", ok, msg, "target", np.round(c, 3), "vm_n", round(vm_n, 3), flush=True)
    if not ok:
        print("PLAN_FAILED")
        return
    q_contact = np.asarray(path['position'][-1], float)[:6]

    rec = dict(seed=args.seed, p_hit=p_hit[:2].round(4).tolist(),
               v_hit=v_hit[:2].round(4).tolist(), n=n[:2].round(4).tolist(),
               vm_n=round(float(vm_n), 4), fang=round(float(fang), 4),
               v_out=v_out[:2].round(4).tolist())
    json.dump(rec, open(os.path.join(args.out, "probe.json"), "w"), indent=1)
    print("PROBE_OK", rec, flush=True)


if __name__ == "__main__":
    main()
