#!/usr/bin/env python3
"""Synthetic demos: analytic puck state + proven v9 strike controller.

The puck is placed on a scripted analytic trajectory; the strike is delegated
to v9's Controller (park -> settle -> facet re-plan -> through-stroke -> engine
contact).  Every episode is validated on real physics and rejected if out of
tolerance.  This reuses the controller that measured 16/16 contact / 2.6 deg
facet error instead of re-inventing the IK.

usage: python synth_samples_v2.py --n 20 --out /dev/shm/fw/synth20
"""
import argparse
import json
import math
import os
import sys

OUR_ARGV = list(sys.argv)
sys.argv = ["synth_samples_v2.py", "1"]
sys.path.insert(0, "/data1/<USER>")
import numpy as np
import sapien

import duel_v9_mpc as V9
sys.path.insert(0, V9.PKG)
os.chdir(V9.PKG)
sys.argv = OUR_ARGV

HZ = 25
SUB = 10
DT = 1.0 / (HZ * SUB)
WALL_X = 0.428
BOARD_E = 0.434
BOARD_F = 0.893
FRICTION = 0.004
PUCK_R = 0.03
CAM_POS = np.array([0.0, 0.00, 2.064])
CAM_TGT = np.array([0.0, 0.06, 0.74])
W, H = 240, 240


def add_cam(task):
    cam = task.scene.add_camera("synth_top", W, H, 0.80, 0.05, 20.0)
    pos = CAM_POS.copy()
    fwd = CAM_TGT - pos
    fwd /= np.linalg.norm(fwd)
    lft = np.cross(np.array([0., 0., 1.]), fwd)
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


def q6(task):
    return np.asarray(task.robot.get_right_arm_jointState()[:6], float)


def hold(task, q, n):
    for _ in range(n):
        task.robot.set_arm_joints(np.asarray(q, np.float32), np.zeros(6, np.float32), "right")
        task._step()


def make_case(kind, seed, surface_z):
    z = surface_z + PUCK_R + 0.0005
    rng = np.random.default_rng(seed)
    if kind == 'straight':
        x = float(rng.uniform(-0.16, 0.16))
        return np.array([x, 0.92, z]), np.array([0., -0.60, 0.])
    if kind == 'bank_side':
        # aim at the side board then let it come back toward our strike line:
        # start near the far side, lateral velocity toward the board
        side = int(rng.choice([-1, 1]))
        return (np.array([-side * 0.28, 0.70, z]),
                np.array([side * 0.32, -0.55, 0.]))
    if kind == 'far_return':
        # post-far-board rebound: already heading back toward us at speed
        return (np.array([float(rng.uniform(-0.10, 0.10)), 0.72, z]),
                np.array([float(rng.uniform(-0.08, 0.08)), -0.72, 0.]))
    if kind == 'slow':
        return (np.array([float(rng.uniform(-0.10, 0.10)), 0.70, z]),
                np.array([float(rng.uniform(-0.03, 0.03)), -0.48, 0.]))
    if kind == 'behind':
        # dead puck in our band, recovered by a poke
        return (np.array([float(rng.uniform(-0.08, 0.08)), -0.05, z]),
                np.array([0., 0.0, 0.]))
    raise ValueError(kind)


def run_one(task, ctrl, kind, seed):
    p0, v0 = make_case(kind, seed, task.surface_z)
    put_puck(task, p0, v0)
    task.launched = True          # _after_step only records hits when launched
    task.phase = 'incoming'
    n_before = len(task.hits)
    st_before = len(ctrl.stats)
    try:
        res = ctrl('right', recover=(kind == 'behind'))
    except Exception as e:
        return dict(ok=False, why='ctrl_exc', err=str(e)[:160])
    # Controller only *starts* the stroke; the outer rally loop normally keeps
    # stepping so contact happens later.  Drive those ticks here.
    if res is not False:
        for _ in range(500):
            task._step()
            if len(task.hits) > n_before:
                break
    if len(task.hits) <= n_before:
        return dict(ok=False, why='no_contact', res=str(res)[:50])

    hit = task.hits[-1]
    v_out = np.asarray(hit.get('puck_velocity_after', hit.get('velocity_after', [0, 0])), float)[:2]
    if v_out.size < 2 or not np.all(np.isfinite(v_out)):
        v_out = np.asarray(task.puck_physics.linear_velocity[:2], float)
    speed = float(np.linalg.norm(v_out))
    # Facet normal is n = normalize(v_out - v_in) (the contact law). Check the
    # shot goes toward the far goal: vy positive, modest lateral component.
    dv = v_out - v0[:2]
    nrm = float(np.linalg.norm(dv))
    n = dv / nrm if nrm > 1e-6 else np.array([0., 1.])
    aim_err = float(math.degrees(math.acos(float(np.clip(n[1], -1, 1)))))
    dn = aim_err
    mz = float(task.mallets['right'].pose.p[2])
    ok = (0.45 <= speed <= 1.75 and v_out[1] > 0.45 and
          abs(v_out[0]) < 0.35 and mz < task.surface_z + 0.07 and dn < 25.0)
    return dict(ok=bool(ok), kind=kind, seed=seed,
                v_in=v0[:2].round(3).tolist(), v_out=v_out.round(3).tolist(),
                speed=round(speed, 3), dn=(None if dn is None else round(dn, 2)),
                mz=round(mz, 4), res=str(res)[:40])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--out', default='/dev/shm/fw/synth20')
    ap.add_argument('--seed', type=int, default=30000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    kinds = ['straight', 'bank_side', 'far_return', 'slow', 'behind']
    task = V9.build_duel(args.seed)
    add_cam(task)
    hold(task, q6(task), 300)
    ctrl = V9.Controller(task)
    records, per_kind = [], {}
    for j in range(args.n):
        kind = kinds[j % len(kinds)]
        seed = args.seed + j
        rec = run_one(task, ctrl, kind, seed)
        rec['kind'] = kind
        records.append(rec)
        if rec.get('ok'):
            per_kind[kind] = per_kind.get(kind, 0) + 1
        print('sample %02d %-11s %s' % (j, kind, json.dumps(rec)), flush=True)
        hold(task, q6(task), 60)
    json.dump(dict(records=records, per_kind=per_kind),
              open(os.path.join(args.out, 'report.json'), 'w'), indent=1)
    print('DONE', per_kind, flush=True)


if __name__ == '__main__':
    main()
