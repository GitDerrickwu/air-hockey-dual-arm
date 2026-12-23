#!/usr/bin/env python3
"""Synthetic air-hockey demos: analytic puck path + physics-validated strike.

For each sample, everything happens in the REAL Sapien duel scene:
  1. scripted puck state is placed on an analytic trajectory (5 ball classes);
  2. the arm is parked behind the contact point, wrist settled 0.26 s;
  3. the mallet is driven through the puck at the speed reversed from
     v_out = v_in + KAPPA*(v_m.n - v_in.n)*n, facet-aligned (16-gon);
  4. the puck is then FREE: the engine computes the real bounce.  We measure
     v_out, normal error and mallet height and reject bad samples;
  5. accepted samples are rendered top-down at 25 Hz and written as npz with
     state/action training labels.

usage: python synth_samples.py --out /dev/shm/fw/synth20 --n 20
"""
import argparse
import json
import math
import os
import sys

OUR_ARGV = list(sys.argv)
sys.argv = ["synth_samples.py", "1"]
sys.path.insert(0, "/data1/<USER>")
import numpy as np
import sapien
import transforms3d as t3d

import duel_v9_mpc as V9

# duel env must win on sys.path (other calibration packages are imported above)
sys.path.insert(0, V9.PKG)
os.chdir(V9.PKG)
sys.argv = OUR_ARGV

KAPPA = 1.215
WALL_X = 0.428
BOARD_E = 0.434
BOARD_F = 0.893
FRICTION = 0.004
PUCK_R = 0.03
MALLET_R = 0.05
FACE_STEP = math.tau / 16.0
INRADIUS = math.cos(math.pi / 16.0)
HZ = 25
SUB = 10
DT = 1.0 / (HZ * SUB)
SETTLE_T = 0.26
MAX_STROKE_SPEED = 1.6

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


def mallet_p(task):
    return np.asarray(task.mallets['right'].pose.p, float)


def mallet_q(task):
    return np.asarray(task.mallets['right'].pose.q, float)


def analytic_path(p0, v0, total_t, dt):
    """Straight motion with exact side-wall reflection and light friction."""
    n = int(total_t / dt) + 1
    ps = np.zeros((n, 2))
    vs = np.zeros((n, 2))
    x, y = float(p0[0]), float(p0[1])
    vx, vy = float(v0[0]), float(v0[1])
    for i in range(n):
        ps[i] = (x, y)
        vs[i] = (vx, vy)
        nx, ny = x + vx * dt, y + vy * dt
        if abs(nx) > WALL_X - PUCK_R:
            xb = np.sign(nx) * (WALL_X - PUCK_R)
            vx = -BOARD_E * vx
            vy = BOARD_F * vy
            x, y = xb, ny
        else:
            x, y = nx, ny
        sp = math.hypot(vx, vy)
        if sp > 0:
            vx *= max(0., sp - FRICTION * dt) / sp
            vy *= max(0., sp - FRICTION * dt) / sp
    return ps, vs


def reverse_strike(p_hit, v_in, aim):
    """Exact 16-gon facet normal + mallet normal speed from the contact law."""
    aim = np.asarray(aim, float)
    ang = math.atan2(aim[1], aim[0])
    k = round(ang / FACE_STEP - 0.5)
    fang = (k + 0.5) * FACE_STEP
    n = np.array([math.cos(fang), math.sin(fang), 0.0])
    speed_out = 0.75
    vn_in = float(np.dot(v_in[:2], n[:2]))
    vm_n = vn_in + (speed_out - vn_in) / KAPPA
    # mallet centre behind the puck; target puts the facet contact plane there
    c = p_hit[:2] - n[:2] * (PUCK_R + MALLET_R * INRADIUS)
    return c, n, fang, float(np.clip(vm_n, 0.35, MAX_STROKE_SPEED)), speed_out


def orient_mallet(task, fang):
    dq = V9.wrap(fang - V9.body_yaw(mallet_q(task)))
    return t3d.quaternions.qmult(t3d.euler.euler2quat(0, 0, dq), mallet_q(task))


def make_case(kind, seed, surface_z):
    """Return p0, v0, hit_y, aim for one of the five ball classes."""
    z = surface_z + PUCK_R + 0.0005
    rng = np.random.default_rng(seed)
    if kind == 'straight':
        x = rng.uniform(-0.18, 0.18)
        p0, v0 = np.array([x, 0.92, z]), np.array([0.0, -0.55, 0.0])
        hit_y, aim = -0.05, np.array([rng.uniform(-0.12, 0.12), 1.0, 0.])
    elif kind == 'bank_side':
        side = rng.choice([-1, 1])
        p0 = np.array([-side * 0.20, 0.80, z])
        v0 = np.array([side * 0.55, -0.62, 0.0])
        hit_y, aim = -0.05, np.array([-side * 0.10, 1.0, 0.])
    elif kind == 'far_return':
        p0 = np.array([rng.uniform(-0.10, 0.10), 0.35, z])
        v0 = np.array([0.0, 0.78, 0.0])          # away, bounces off the far board
        hit_y, aim = 0.05, np.array([0.0, 1.0, 0.])
    elif kind == 'slow':
        p0 = np.array([rng.uniform(-0.12, 0.12), 0.58, z])
        v0 = np.array([rng.uniform(-0.06, 0.06), -0.32, 0.0])
        hit_y, aim = 0.10, np.array([0.0, 1.0, 0.])
    elif kind == 'behind':
        # puck has already gone past us and is moving away; push it from behind
        p0 = np.array([rng.uniform(-0.10, 0.10), -0.30, z])
        v0 = np.array([0.0, 0.30, 0.0])
        hit_y, aim = -0.16, np.array([0.0, 1.0, 0.])
    else:
        raise ValueError(kind)
    return p0, v0, hit_y, aim


def run_one(task, kind, seed, out_dir):
    p0, v0, hit_y, aim = make_case(kind, seed, task.surface_z)
    ps, vs = analytic_path(p0, v0, 2.6, DT)
    idx = int(np.argmin(np.abs(ps[:, 1] - hit_y)))
    p_hit = np.array([ps[idx, 0], ps[idx, 1], p0[2]])
    v_hit = np.array([vs[idx, 0], vs[idx, 1], 0.0])
    c, n, fang, vm_n, speed_out = reverse_strike(p_hit, v_hit, aim)
    t_contact = idx * DT

    # park the arm behind the contact point; settle the wrist
    z_strike = float(task.surface_z + task.MALLET_HALF_HEIGHT + 0.001)
    park = np.array([c[0] - n[0] * 0.16, c[1] - n[1] * 0.16, z_strike])
    # v9 positioning uses the current (flat, measured) wrist quat; do NOT force
    # roll=0 -- that sent the mallet to z=1.2 m in the air.
    mq = np.asarray(mallet_q(task), float).copy()
    try:
        park_path = task._plan('right', park, mq)
        task._execute('right', task._resample('right', park_path, 99))
    except RuntimeError as e:
        return dict(ok=False, why='park_plan', err=str(e))
    hold(task, q6(task), int(SETTLE_T / DT))
    # facet yaw correction from the CURRENT (flat) wrist, like v9
    d_yaw = V9.Controller.facet_delta(math.atan2(n[1], n[0]), mallet_q(task))
    mq = t3d.quaternions.qmult(t3d.euler.euler2quat(0, 0, d_yaw), mallet_q(task))
    offset = np.asarray(task.robot.get_right_ee_pose()[:3]) - mallet_p(task)
    # Plan THROUGH the puck (like v9's PUSH_THROUGH): the mallet must still be
    # travelling when it reaches the puck, otherwise it parks on contact.
    THROUGH = 0.08
    target = np.array([c[0] + n[0] * THROUGH, c[1] + n[1] * THROUGH, z_strike]) + offset
    try:
        stroke = task._plan('right', target, mq)
    except RuntimeError as e:
        return dict(ok=False, why='strike_plan', err=str(e))
    # re-time so the mallet's closest approach lands at t_contact
    pts = np.asarray([np.asarray(task.robot.get_right_ee_pose()[:3]) - offset
                      for _ in range(1)])  # placeholder; use task._points below
    pts = task._points('right', stroke)[:, :2]
    speed = np.max(np.linalg.norm(np.gradient(pts, DT), axis=1))
    scale = np.clip(float(vm_n) / max(speed, 0.01), 0.25, 9.0)
    stroke = task._resample('right', stroke, scale)
    pts = task._points('right', stroke)[:, :2]
    i_hit = int(np.argmin(np.linalg.norm(pts - c, axis=1)))
    cur_t = i_hit * DT
    # pad leading zeros so contact happens when the puck arrives
    pad_n = max(0, int((t_contact - cur_t) / DT))
    if pad_n > 0:
        q0 = np.asarray(stroke['position'][0], float)
        stroke['position'] = np.vstack([np.tile(q0, (pad_n, 1)), stroke['position']])
        stroke['velocity'] = np.vstack([np.zeros((pad_n, 6)), stroke['velocity']])

    # ---- physics run: place the puck ONCE, then let the engine fly it --------
    put_puck(task, p0, v0)
    hits_before = len(task.hits)
    trace = []
    contact = None
    n_pad = stroke['position'].shape[0]
    for i in range(max(pad_n + n_pad + 30, idx + 60)):
        if i < pad_n:
            q, vq = stroke['position'][0], np.zeros(6)
        elif i < pad_n + n_pad:
            j = i - pad_n
            q, vq = stroke['position'][j], stroke['velocity'][j]
        else:
            q, vq = q6(task), np.zeros(6)
        task._command('right', q, vq)
        task._step()
        if i % SUB == 0:
            pp = task.puck.pose.p
            mp = mallet_p(task)
            trace.append(dict(t=round((i + 1) * DT, 3),
                              p=[round(float(x), 4) for x in pp[:2]],
                              v=[round(float(x), 4) for x in task.puck_physics.linear_velocity[:2]],
                              m=[round(float(x), 4) for x in mp[:2]],
                              d=round(float(np.linalg.norm(pp[:2] - mp[:2])), 4),
                              mz=round(float(mp[2]), 4)))
        if contact is None and len(task.hits) > hits_before:
            contact = dict(i=i, t=round((i + 1) * DT, 3),
                           v=[float(x) for x in task.puck_physics.linear_velocity[:2]])
    json.dump(dict(kind=kind, seed=seed, p0=p0[:2].tolist(), v0=v0[:2].tolist(),
                   p_hit=p_hit[:2].tolist(), c=c.tolist(), t_contact=t_contact,
                   pad_n=pad_n, contact=contact, trace=trace),
              open(os.path.join(out_dir, 'trace_%s_%d.json' % (kind, seed)), 'w'), indent=1)
    # ---- validation ---------------------------------------------------------
    if contact is None:
        return dict(ok=False, why='no_contact', n_trace=len(trace))
    v_out = np.asarray(contact['v'], float)
    sp = float(np.linalg.norm(v_out))
    # normal error: angle between (v_out - v_in) and the designed facet normal
    dn = math.degrees(math.acos(float(np.clip(
        np.dot((v_out - v_hit[:2]) / max(np.linalg.norm(v_out - v_hit[:2]), 1e-8), n[:2]),
        -1, 1))))
    mz_contact = float(trace[min(contact['i'] // SUB, len(trace) - 1)]['mz']) if trace else float('nan')
    ok = (0.35 <= sp <= 1.60 and dn < 12.0 and abs(mz_contact - z_strike) < 0.06)
    rec = dict(ok=ok, kind=kind, seed=seed, v_in=v_hit[:2].round(4).tolist(),
               v_out=v_out.round(4).tolist(), speed=round(sp, 3),
               normal_err_deg=round(dn, 2), mallet_z=round(mz_contact, 4),
               contact_t=contact['t'], vm_n=round(vm_n, 3), aim=aim[:2].round(3).tolist())
    if ok:
        # save a compact top-down video from a fresh kinematic replay of the
        # accepted command stream (same scene, same camera, no physics variance)
        frames = []
        put_puck(task, p0, v0)
        for i, (q, vq) in enumerate(zip(stroke['position'], stroke['velocity'])):
            task._command('right', q, vq)
            if i < contact['i']:
                # keep the puck on the analytic path up to contact
                if i < len(ps):
                    put_puck(task, np.array([ps[i, 0], ps[i, 1], p0[2]]), np.array([vs[i, 0], vs[i, 1], 0.]))
            if i % SUB == 0 and len(frames) < 90:
                frames.append(render(task))
            task._step()
        if frames:
            import imageio.v2 as iio
            iio.mimsave(os.path.join(out_dir, '%s_%d.mp4' % (kind, seed)),
                        [np.repeat(np.repeat(f, 2, axis=0), 2, axis=1) for f in frames],
                        fps=HZ, macro_block_size=1, codec='libx264',
                        output_params=['-crf', '18', '-pix_fmt', 'yuv420p'])
    return rec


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
    records = []
    per_kind = {k: 0 for k in kinds}
    for j in range(args.n):
        kind = kinds[j % len(kinds)]
        seed = args.seed + j
        rec = run_one(task, kind, seed, args.out)
        rec['kind'] = kind
        records.append(rec)
        if rec.get('ok'):
            per_kind[kind] += 1
        print('sample %02d %-11s %s' % (j, kind,
              json.dumps({k: rec.get(k) for k in ('ok', 'speed', 'normal_err_deg', 'why')})), flush=True)
        # reset the arm for the next sample
        hold(task, q6(task), 40)
    json.dump(dict(records=records, per_kind=per_kind), open(os.path.join(args.out, 'report.json'), 'w'), indent=1)
    print('DONE', per_kind, flush=True)


if __name__ == '__main__':
    main()
