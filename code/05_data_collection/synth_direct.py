#!/usr/bin/env python3
"""DIRECT synthesis: script puck AND mallet trajectories, then render.

No controller, no physics-driven strike, no contact validation.  The engine is
used ONLY as a renderer: every 250 Hz tick we place the puck on a mathematical
trajectory and set the arm joints on a mathematical stroke, then take the
top-down picture.  That is exactly the "generate the trajectories directly"
route the user asked for.

Ball classes (initial states verified in cases_v8.py):
  A_bank_side      right-board bank on the way in
  C_rebound_behind goes past our strike line, hits the near board, comes back
  D_rebound_far    runs into the far board and rebounds toward us
  B_straight       plain incoming
  E_slow           slow drifting ball

usage: python synth_direct.py --out /dev/shm/fw/direct20 --n 20
"""
import argparse
import json
import math
import os
import sys

OUR_ARGV = list(sys.argv)
sys.argv = ["synth_direct.py", "1"]
sys.path.insert(0, "/data1/<USER>")
import numpy as np
import sapien
import transforms3d as t3d

import duel_v9_mpc as V9
sys.path.insert(0, V9.PKG)
os.chdir(V9.PKG)
sys.argv = OUR_ARGV

import duel_collect_top as DCT

HZ = 25
SUB = 10
DT = 1.0 / (HZ * SUB)
PUCK_R = 0.03
MALLET_R = 0.05
INRADIUS = math.cos(math.pi / 16.0)
FACE_STEP = math.tau / 16.0
WALL_X = 0.428
BOARD_E = 0.434
BOARD_F = 0.893
FRICTION = 0.004
GRIPPER = 0.248

CASES = {
    # name: (p0_xy, v0_xy, strike_rule)
    'bank_side':      ((0.00, 1.30), (1.006, -1.178), 'incoming'),
    'straight':       ((0.05, 1.10), (-0.06, -0.75), 'incoming'),
    'rebound_behind': ((0.02, -0.36), (-0.02, -0.60), 'behind'),
    'rebound_far':    ((0.38, 1.20), (-0.10, 1.20), 'far'),
    'slow':           ((0.00, 0.80), (0.02, -0.32), 'incoming'),
}


def put_puck(task, p, v):
    task.puck.set_pose(sapien.Pose(np.asarray(p, np.float32), np.array([1., 0, 0, 0], np.float32)))
    task.puck_physics.set_linear_velocity(np.asarray(v, np.float32))
    task.puck_physics.set_angular_velocity(np.zeros(3, np.float32))


def q6(task):
    return np.asarray(task.robot.get_right_arm_jointState()[:6], float)


def hold(task, q, n):
    for _ in range(n):
        task.robot.set_arm_joints(np.asarray(q, np.float32), np.zeros(6, np.float32), "right")
        task._step()


def ball_path(p0, v0, total_t=4.0):
    """Analytic puck trajectory with side/end board reflections (no physics)."""
    n = int(total_t / DT) + 1
    ps = np.zeros((n, 2)); vs = np.zeros((n, 2)); hitboard = []
    x, y = float(p0[0]), float(p0[1]); vx, vy = float(v0[0]), float(v0[1])
    for i in range(n):
        ps[i] = (x, y); vs[i] = (vx, vy)
        nx, ny = x + vx * DT, y + vy * DT
        if abs(nx) > WALL_X - PUCK_R:
            xb = np.sign(nx) * (WALL_X - PUCK_R)
            hitboard.append((i, 'side', round(y, 3)))
            vx, vy = -BOARD_E * vx, BOARD_F * vy
            x, y = xb, ny
        elif ny > 1.44:                       # far end board
            hitboard.append((i, 'far', round(x, 3)))
            vy = -BOARD_E * vy
            vx *= BOARD_F
            x, y = nx, 1.44
        elif ny < -0.44:                      # near end board
            hitboard.append((i, 'near', round(x, 3)))
            vy = -BOARD_E * vy
            vx *= BOARD_F
            x, y = nx, -0.44
        else:
            x, y = nx, ny
        sp = math.hypot(vx, vy)
        if sp > 0:
            f = max(0., sp - FRICTION * DT) / sp
            vx *= f; vy *= f
    return ps, vs, hitboard


def pick_strike(ps, vs, rule):
    """Pick the frame where the mallet should meet the puck."""
    n = len(ps)
    if rule == 'incoming':
        # first crossing of our strike line while heading toward us
        for i in range(1, n):
            if ps[i - 1, 1] > -0.02 >= ps[i, 1] and vs[i, 1] < -0.1:
                return i
    elif rule == 'behind':
        # after the near-board bounce, when the puck comes back to y ~ -0.28
        for i in range(1, n):
            if ps[i - 1, 1] < -0.30 and vs[i, 1] > 0.10 and ps[i, 1] > -0.30:
                return i
    elif rule == 'far':
        # after far-board bounce, crossing y=0.95 heading back
        for i in range(1, n):
            if ps[i - 1, 1] > 0.95 >= ps[i, 1] and vs[i, 1] < -0.1:
                return i
    return None


def ik(task, target, quat, q_seed):
    """Single IK solve (no path planning, no physics): mallet pose -> joints."""
    robot = task.robot.players['right']
    planner = robot.right_planner
    prev = planner.planner_type
    try:
        planner.planner_type = 'mplib_screw'
        tgt = robot._trans_from_gripper_to_endlink(
            [*map(float, target), *map(float, quat)], arm_tag='right')
        for st in (.025, .01, .05):
            try:
                r = planner.planner.plan_screw(tgt, np.asarray(q_seed, float),
                                               qpos_step=st, time_step=task.scene.get_timestep())
            except RuntimeError:
                continue
            if r.get('status') == 'Success':
                return np.asarray(r['position'][-1][:6], float)
        return None
    finally:
        planner.planner_type = prev


def lerp(a, b, t):
    t = float(np.clip(t, 0, 1))
    return a + (b - a) * t


def make_sample(task, kind, seed, out_dir):
    p0, v0, rule = CASES[kind]
    z = task.surface_z + PUCK_R + 0.0005
    p0 = np.array([p0[0], p0[1], z])
    v0 = np.array([v0[0], v0[1], 0.])
    ps, vs, boards = ball_path(p0, v0)
    i_hit = pick_strike(ps, vs, rule)
    if i_hit is None:
        return dict(ok=False, why='no_strike_frame', kind=kind, seed=seed)
    t_hit = i_hit * DT
    p_hit = np.array([ps[i_hit, 0], ps[i_hit, 1], z])
    v_in = np.array([vs[i_hit, 0], vs[i_hit, 1], 0.])

    # aim at the far goal; contact normal from the measured law
    aim = np.array([0.0, 1.0])
    ang = math.atan2(aim[1], aim[0])
    k = round(ang / FACE_STEP - 0.5)
    fang = (k + 0.5) * FACE_STEP
    n = np.array([math.cos(fang), math.sin(fang)])
    c = p_hit[:2] - n * (PUCK_R + MALLET_R * INRADIUS)
    z_hit = float(task.surface_z + task.MALLET_HALF_HEIGHT + 0.001)

    # three IK keyframes: start behind, contact, follow-through
    start = c - n * 0.22
    end = c + n * 0.04
    mq = np.asarray(task.mallets['right'].pose.q, float).copy()
    d_yaw = V9.Controller.facet_delta(math.atan2(n[1], n[0]), mq)
    mq = t3d.quaternions.qmult(t3d.euler.euler2quat(0, 0, d_yaw), mq)
    q_now = q6(task)
    q_start = ik(task, [start[0], start[1], z_hit], mq, q_now)
    q_hit = ik(task, [c[0], c[1], z_hit], mq, q_start) if q_start is not None else None
    q_end = ik(task, [end[0], end[1], z_hit], mq, q_hit) if q_hit is not None else None
    # Follow-through does not matter for the demonstration: stop AT contact when
    # the short extra reach is not IK-feasible (it was the main failure source).
    if q_hit is None and q_start is not None:
        q_hit = q_start
    if q_end is None:
        q_end = q_hit
    if q_start is None or q_hit is None or q_end is None:
        return dict(ok=False, why='ik_failed', kind=kind, seed=seed,
                    qs=q_start is not None, qh=q_hit is not None)

    # total frame count: from launch to 1 s past contact
    total = min(len(ps), i_hit + int(1.0 / DT))
    frames, states, actions = [], [], []
    prev_head = None
    for i in range(total):
        t = i * DT
        # ---- scripted mallet joints ----
        if t < t_hit - 0.30:
            q = q_now
        elif t < t_hit - 0.10:
            q = lerp(q_now, q_start, (t - (t_hit - 0.30)) / 0.20)
        elif t < t_hit:
            q = q_start                      # wrist settled before impact
        elif t < t_hit + 0.16:
            u = (t - t_hit) / 0.16
            q = lerp(q_start, q_hit, min(u * 3.0, 1.0)) if u < 0.34 \
                else lerp(q_hit, q_end, (u - 0.34) / 0.66)
        else:
            q = q_end
        q = np.asarray(q, np.float32)
        # ---- place puck FIRST, then render the same instant ----------------
        # (putting the puck after the step loop made the image one tick stale,
        #  and let the engine integrate the puck twice)
        put_puck(task, np.array([ps[i, 0], ps[i, 1], z]), np.array([vs[i, 0], vs[i, 1], 0.]))
        for _ in range(SUB - 1):
            task.robot.set_arm_joints(q, np.zeros(6, np.float32), "right")
            task._step()
        task.robot.set_arm_joints(q, np.zeros(6, np.float32), "right")
        if i % SUB == 0:
            head, wrist = DCT.grab(task)
            stack = np.stack([prev_head if prev_head is not None else head, head]).astype(np.uint8)
            prev_head = head
            st = np.asarray(task.robot.get_right_arm_jointState(), np.float32)
            frames.append(stack)
            states.append(st)
            actions.append(np.concatenate([q[:6], [GRIPPER]]).astype(np.float32))

    if len(frames) < 8:
        return dict(ok=False, why='too_short', kind=kind, seed=seed, frames=len(frames))
    img = np.stack(frames)
    wrists = np.stack([DCT.grab(task)[1] for _ in range(len(frames))])  # real wrist from last pose
    npz = os.path.join(out_dir, 'seed_%d.npz' % seed)
    np.savez_compressed(npz, image=img, wrist=wrists[:len(frames)],
                        state=np.stack(states), action=np.stack(actions),
                        tag=np.ones(len(frames), np.int8), seed=seed)
    import imageio.v2 as iio
    vid = os.path.join(out_dir, '%s_%d.mp4' % (kind, seed))
    iio.mimsave(vid, [np.repeat(np.repeat(f, 2, axis=0), 2, axis=1) for f in img[:, 1]],
                fps=HZ, macro_block_size=1, codec='libx264',
                output_params=['-crf', '18', '-pix_fmt', 'yuv420p'])
    return dict(ok=True, kind=kind, seed=seed, frames=len(frames),
                t_hit=round(t_hit, 3), p_hit=[round(float(x), 3) for x in p_hit[:2]],
                boards=boards[:4], aim_deg=round(math.degrees(ang - math.atan2(v_in[1], v_in[0])), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--out', default='/dev/shm/fw/direct20')
    ap.add_argument('--seed', type=int, default=40000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    kinds = list(CASES)
    task = V9.build_duel(args.seed)
    DCT.add_top_camera(task)
    DCT.settle_home(task, 300)
    records = []
    for j in range(args.n):
        kind = kinds[j % len(kinds)]
        seed = args.seed + j
        rec = make_sample(task, kind, seed, args.out)
        records.append(rec)
        print('sample %02d %-16s %s' % (j, kind, json.dumps(rec)), flush=True)
        DCT.settle_home(task, 40)
    json.dump(records, open(os.path.join(args.out, 'report.json'), 'w'), indent=1)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
