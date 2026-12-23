#!/usr/bin/env python3
"""20 synthetic demos WITH rendered top-down frames and training labels.

Analytic puck state -> v9 Controller strike -> real physics validation.
For accepted samples we record 25 Hz top-down frames + wrist + 7-dim state and
the 250 Hz joint-target-derived action, exactly like duel_collect_top.py.

usage: python synth_samples_v3.py --n 20 --out /dev/shm/fw/synth20v3
"""
import argparse
import json
import math
import os
import sys

OUR_ARGV = list(sys.argv)
sys.argv = ["synth_samples_v3.py", "1"]
sys.path.insert(0, "/data1/<USER>")
import numpy as np
import sapien

import duel_v9_mpc as V9
sys.path.insert(0, V9.PKG)
os.chdir(V9.PKG)
sys.argv = OUR_ARGV

import duel_collect_top as DCT      # has add_cam/grab/ExpertSampler/build_labels

HZ = 25
SUB = 10
DT = 1.0 / (HZ * SUB)
PUCK_R = 0.03
CAM_POS = np.array([0.0, 0.00, 2.064])
CAM_TGT = np.array([0.0, 0.06, 0.74])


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
        return (np.array([float(rng.uniform(-0.16, 0.16)), 0.92, z]),
                np.array([0., -0.60, 0.]))
    if kind == 'bank_side':
        side = int(rng.choice([-1, 1]))
        return (np.array([-side * 0.28, 0.70, z]), np.array([side * 0.32, -0.55, 0.]))
    if kind == 'far_return':
        return (np.array([float(rng.uniform(-0.10, 0.10)), 0.72, z]),
                np.array([float(rng.uniform(-0.08, 0.08)), -0.72, 0.]))
    if kind == 'slow':
        return (np.array([float(rng.uniform(-0.10, 0.10)), 0.70, z]),
                np.array([float(rng.uniform(-0.03, 0.03)), -0.48, 0.]))
    if kind == 'behind':
        return (np.array([float(rng.uniform(-0.08, 0.08)), -0.05, z]),
                np.array([0., 0., 0.]))
    raise ValueError(kind)


def run_one(task, ctrl, kind, seed, out_dir):
    p0, v0 = make_case(kind, seed, task.surface_z)
    put_puck(task, p0, v0)
    task.launched = True
    task.phase = 'incoming'
    n_before = len(task.hits)

    sampler = DCT.ExpertSampler(task)
    sampler.install()
    try:
        res = ctrl('right', recover=(kind == 'behind'))
        if res is not False:
            for _ in range(500):
                task._step()
                if len(task.hits) > n_before:
                    break
    except Exception as e:
        sampler.restore()
        return dict(ok=False, why='ctrl_exc', err=str(e)[:120])
    sampler.restore()

    if len(task.hits) <= n_before:
        return dict(ok=False, why='no_contact', res=str(res)[:40])
    hit = task.hits[-1]
    v_out = np.asarray(hit.get('puck_velocity_after', [0, 0]), float)[:2]
    speed = float(np.linalg.norm(v_out))
    dv = v_out - v0[:2]
    n = dv / max(float(np.linalg.norm(dv)), 1e-6)
    aim = float(math.degrees(math.acos(float(np.clip(n[1], -1, 1)))))
    mz = float(task.mallets['right'].pose.p[2])
    ok = (0.45 <= speed <= 1.75 and v_out[1] > 0.45 and abs(v_out[0]) < 0.35
          and mz < task.surface_z + 0.07 and aim < 25.0)
    rec = dict(ok=bool(ok), kind=kind, seed=seed, speed=round(speed, 3),
               v_out=v_out.round(3).tolist(), aim_deg=round(aim, 2), mz=round(mz, 4))
    if not ok or len(sampler.rec) < 6:
        return rec

    # Build training labels with the same converter as the expert collector.
    rows = DCT.build_labels(sampler)
    img = np.stack([r['image'] for r in rows]).astype(np.uint8)      # (T,2,240,240,3)
    wrist = np.stack([r['wrist'] for r in rows]).astype(np.uint8)
    state = np.stack([r['state'] for r in rows]).astype(np.float32)
    action = np.stack([np.concatenate([np.asarray(r['action'][:6], float), [0.248]])
                       for r in rows]).astype(np.float32)
    tag = np.ones(len(rows), np.int8)
    np.savez_compressed(os.path.join(out_dir, 'seed_%d.npz' % seed),
                        image=img[:120], wrist=wrist[:120], state=state[:120],
                        action=action[:120], tag=tag[:120], seed=seed)
    # top-down video for inspection (current frame of each 25 Hz stack)
    import imageio.v2 as iio
    frames = [np.repeat(np.repeat(f, 2, axis=0), 2, axis=1) for f in img[:120, 1]]
    iio.mimsave(os.path.join(out_dir, '%s_%d.mp4' % (kind, seed)), frames,
                fps=HZ, macro_block_size=1, codec='libx264',
                output_params=['-crf', '18', '-pix_fmt', 'yuv420p'])
    rec['frames'] = min(120, len(rows))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--out', default='/dev/shm/fw/synth20v3')
    ap.add_argument('--seed', type=int, default=30000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    kinds = ['straight', 'bank_side', 'far_return', 'slow', 'behind']
    task = V9.build_duel(args.seed)
    DCT.add_top_camera(task)
    hold(task, q6(task), 300)
    ctrl = V9.Controller(task)
    records, per_kind = [], {}
    for j in range(args.n):
        kind = kinds[j % len(kinds)]
        seed = args.seed + j
        rec = run_one(task, ctrl, kind, seed, args.out)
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
