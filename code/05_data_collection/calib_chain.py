#!/usr/bin/env python3
"""Calibrate the whole right-arm execution chain, in one pass.

Three things have been conflated so far and need to be separated:

  A. Frame geometry.  The planner takes an *endlink* (flange) pose, but every
     hockey target is expressed as a *mallet centre* pose.  The expert never
     hardcodes the difference: right before each stroke it measures
         off = ee_pose.p - mallet.pose.p
     and plans to `mallet_target + off`.  That offset is fixed in the LINK
     frame (it rotates with the wrist), so the correct general form is
         ee_target = mallet_target + R(target_quat) @ off_link
     with off_link = R(home_quat)^T @ (ee_home - mallet_home).
     A is the test that this form is right, including yaw.

  B. Planning accuracy.  Does "plan to ee_target, execute, measure mallet"
     actually land on the mallet target, all over the strike plane?
     (The planner is known to lie: status Success with 0.4-0.6 m real error.)

  C. Direct joint servo (the path the pi0.5 policy actually uses -- it never
     touches the planner).  How long does a commanded joint target take to
     arrive, and how far does the mallet lag behind?  This is what limits the
     policy's stroke timing, and it is measured here with the same
     set_arm_joints(25 Hz staircase, qdot clip) protocol as push_action.

Output: json + a readable report on stdout.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

PKG = "/data/<USER>/robotwin_env/AUBO_i5H_AirHockey_pkg/AUBO_i5H_AirHockey"
SMALLNET = "/data/<USER>/smallnet_v3"
os.chdir(PKG)
sys.path.insert(0, PKG)
sys.path.insert(0, SMALLNET)

import numpy as np
import s1_common as S1

HZ = 25.0
SUB = 10                     # 250 Hz physics / 25 Hz policy


# ---------------------------------------------------------------- quaternions
def q2m(q):
    """w,x,y,z -> rotation matrix."""
    w, x, y, z = map(float, q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], float)


def qmul(a, b):
    aw, ax, ay, az = map(float, a)
    bw, bx, by, bz = map(float, b)
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], float)


def yaw_quat(th):
    return np.array([math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)], float)


# --------------------------------------------------------------------- scene
def build_env(seed):
    args = S1.load_args(Path(PKG), os.path.join(PKG, "task_config"))
    from envs import air_hockey as task_module
    task = task_module.air_hockey()
    task.setup_demo(now_ep_num=0, seed=seed, **args)
    task.launched = False
    return task


def hold(task, q, n):
    q = np.asarray(q, float).astype(np.float32)
    z = np.zeros(6, np.float32)
    for _ in range(n):
        task.robot.set_arm_joints(q, z, "right")
        task.scene.step()
        task._after_step()


def mallet_p(task):
    return np.asarray(task.mallet.get_pose().p, float)


def mallet_q(task):
    return np.asarray(task.mallet.get_pose().q, float)


def ee_p(task):
    return np.asarray(task.robot.get_right_ee_pose()[:3], float)


def ee_q(task):
    return np.asarray(task.robot.get_right_ee_pose()[3:7], float)


def joint_q(task):
    """Commanded joints.  NOT the physics state -- see actual_q()."""
    return np.asarray(task.robot.get_right_arm_jointState()[:6], float)


def actual_q(task):
    """Physics joints, the truth."""
    return np.asarray(task.robot.right_entity.get_qpos(), float)[:6].copy()


def blocked_rad(task):
    return float(np.linalg.norm(joint_q(task) - actual_q(task)))


def plan_to_ee(task, ee_target, quat, q_start, steps=(0.025, 0.01, 0.05)):
    """Screw plan to an explicit endlink pose. Returns (ok, end_q6, status)."""
    planner = task.robot.right_planner
    prev = planner.planner_type
    try:
        planner.planner_type = "mplib_screw"
        target = task.robot._trans_from_gripper_to_endlink(
            [*map(float, ee_target), *map(float, quat)], arm_tag="right")
        res = {"status": "unplanned"}
        for st in steps:
            try:
                res = planner.planner.plan_screw(
                    target, np.asarray(q_start, float),
                    qpos_step=st, time_step=task.scene.get_timestep())
            except RuntimeError as exc:
                res = {"status": str(exc)}
            if res.get("status") == "Success":
                return True, np.asarray(res["position"], float)[-1][:6], ""
        return False, None, str(res.get("status"))
    finally:
        planner.planner_type = prev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/dev/shm/fw/calib")
    ap.add_argument("--seed", type=int, default=60000)
    ap.add_argument("--settle", type=int, default=350)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    task = build_env(args.seed)
    home6 = joint_q(task)
    hold(task, home6, 350)

    m0, e0, q0 = mallet_p(task), ee_p(task), ee_q(task)
    z_strike = float(task.surface_z + task.MALLET_HALF_HEIGHT + 0.001)
    R0 = q2m(q0)
    off_link = R0.T @ (e0 - m0)
    print("=== A. frame geometry ===")
    print("  surface_z %.4f  z_strike %.4f" % (task.surface_z, z_strike))
    print("  mallet %s" % np.round(m0, 4))
    print("  ee     %s   ee-mallet %s" % (np.round(e0, 4), np.round(e0 - m0, 4)))
    print("  |ee-mallet| %.4f   off in link frame %s"
          % (np.linalg.norm(e0 - m0), np.round(off_link, 4)), flush=True)

    report = {"z_strike": z_strike, "home": {"mallet": m0.round(4).tolist(),
                                             "ee": e0.round(4).tolist(),
                                             "off_link": off_link.round(5).tolist(),
                                             "off_world_norm": round(float(np.linalg.norm(e0 - m0)), 4)}}

    # ---- A: is the offset really rigid in the link frame? (yaw sweep)
    probe_m = np.array([0.00, -0.30, z_strike])
    yaw_rows = []
    print("\n  yaw sweep at mallet (%.2f,%.2f):" % (probe_m[0], probe_m[1]))
    for deg in (0, 90, 180, 270):
        th = math.radians(deg)
        qt = qmul(yaw_quat(th), q0)
        ee_t = probe_m + q2m(qt) @ off_link
        hold(task, home6, 300)
        ok, endq, msg = plan_to_ee(task, ee_t, qt, home6)
        row = {"yaw_deg": deg, "plan": bool(ok), "ee_target": ee_t.round(4).tolist()}
        if ok:
            hold(task, endq, args.settle)
            me, ee_now = mallet_p(task), ee_p(task)
            live = ee_now - me
            pred = q2m(qt) @ off_link
            row.update({
                "mallet": me.round(4).tolist(),
                "mallet_err": round(float(np.linalg.norm(me - probe_m)), 4),
                "ee_err_target": round(float(np.linalg.norm(ee_now - ee_t)), 4),
                "off_live": live.round(4).tolist(),
                "off_pred": pred.round(4).tolist(),
                "off_resid": round(float(np.linalg.norm(live - pred)), 4),
            })
        else:
            row["status"] = msg
        yaw_rows.append(row)
        print("    yaw %3d  plan %-5s %s" % (deg, ok, {k: v for k, v in row.items()
                                                      if k in ("mallet_err", "ee_err_target", "off_resid")}),
              flush=True)
    report["yaw_sweep"] = yaw_rows

    # ---- B: planning accuracy over the strike plane, flat face
    print("\n=== B. plan -> mallet accuracy (flat face) ===")
    xs = [-0.30, -0.18, -0.06, 0.06, 0.18, 0.28]
    ys = [-0.44, -0.36, -0.28, -0.20, -0.12]
    grid = []
    errs = []
    print("        " + "".join("x=%+.2f " % x for x in xs))
    for y in ys:
        cells = []
        line = "y=%+.2f " % y
        for x in xs:
            tgt = np.array([x, y, z_strike])
            hold(task, home6, 300)
            o = q2m(ee_q(task)).T @ (ee_p(task) - mallet_p(task))
            qt = ee_q(task)
            ee_t = tgt + q2m(qt) @ o
            ok, endq, msg = plan_to_ee(task, ee_t, qt, home6)
            if not ok:
                cells.append({"x": x, "plan": False, "status": msg})
                line += "   --   "
                continue
            hold(task, endq, args.settle)
            me = mallet_p(task)
            err = float(np.linalg.norm(me - tgt))
            errs.append(err)
            cells.append({"x": x, "plan": True, "err": round(err, 4),
                          "mallet": me.round(3).tolist()})
            line += "  %.3f " % err
        grid.append({"y": y, "cells": cells})
        print(line, flush=True)
    report["plan_grid"] = grid
    if errs:
        report["plan_acc"] = {"n": len(errs), "med": round(float(np.median(errs)), 4),
                              "p90": round(float(np.percentile(errs, 90)), 4),
                              "max": round(float(np.max(errs)), 4)}
        print("  err med %.4f p90 %.4f max %.4f  (n=%d)"
              % (report["plan_acc"]["med"], report["plan_acc"]["p90"],
                 report["plan_acc"]["max"], len(errs)), flush=True)

    # ---- C: direct joint servo, i.e. the pi0.5 executor path
    print("\n=== C. joint servo tracking (pi0.5 path: 25 Hz staircase @ qdot clip 3.0) ===")
    tgt_m = np.array([0.10, -0.30, z_strike])
    hold(task, home6, 300)
    o = q2m(ee_q(task)).T @ (ee_p(task) - mallet_p(task))
    qt = ee_q(task)
    ok, q_stroke, msg = plan_to_ee(task, tgt_m + q2m(qt) @ o, qt, home6)
    servo = {"target_mallet": tgt_m.round(3).tolist(), "plan": bool(ok)}
    if ok:
        q_now = actual_q(task)
        print("  |dq| home->stroke %.3f rad" % np.linalg.norm(q_stroke - q_now))
        hist = []
        n_frame = 18                      # 0.72 s of staircase
        for k in range(n_frame):
            a = (k + 1) / n_frame
            qt = q_now + a * (q_stroke - q_now)
            qdot = np.clip((qt - actual_q(task)) * HZ, -3.0, 3.0)
            for _ in range(SUB):
                task.robot.set_arm_joints(qt.astype(np.float32),
                                          qdot.astype(np.float32), "right")
                task.scene.step()
                task._after_step()
            hist.append({"t": round((k + 1) / HZ, 3),
                         "block": round(blocked_rad(task), 4),
                         "merr": round(float(np.linalg.norm(mallet_p(task) - tgt_m)), 4)})
        for k in range(30):
            task.robot.set_arm_joints(q_stroke.astype(np.float32),
                                      np.zeros(6, np.float32), "right")
            task.scene.step()
            task._after_step()
        servo["settle_block"] = round(blocked_rad(task), 4)
        servo["settle_merr"] = round(float(np.linalg.norm(mallet_p(task) - tgt_m)), 4)
        servo["hist"] = hist
        print("  staircase: first merr %.3f -> last %.3f | max block %.4f rad"
              % (hist[0]["merr"], hist[-1]["merr"], max(h["block"] for h in hist)))
        print("  after settle: block %.4f rad  merr %.4f"
              % (servo["settle_block"], servo["settle_merr"]), flush=True)
    report["servo"] = servo

    with open(os.path.join(args.out, "calib.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print("\nwrote %s/calib.json" % args.out, flush=True)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("total %.1fs" % (time.time() - t0))
