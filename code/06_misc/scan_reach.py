#!/usr/bin/env python3
"""Map the right-arm mallet reachable set on the strike plane.

For a puck lying on the table at (x, y), can this arm put the mallet there at
strike height?  Grid-scan the strike plane with the same mplib screw planner the
v8 expert uses (collision-aware, full 6-DOF pose), trying several face yaws, and
confirm a sample of the successes by actually driving the arm and measuring the
mallet afterwards.

Output (json): per-cell success flag, plus per-x-slice and per-y-slice spans.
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
import sapien
import s1_common as S1

sys.path.insert(0, "/data1/<USER>")
from hockey_frame import (q2m, qmul, yaw_quat, mallet_p, ee_p, ee_q,
                          cmd_q, actual_q, blocked_rad,
                          ee_target_for_mallet, off_link)


def build_env(seed):
    args = S1.load_args(Path(PKG), os.path.join(PKG, "task_config"))
    from envs import air_hockey as task_module
    task = task_module.air_hockey()
    task.setup_demo(now_ep_num=0, seed=seed, **args)
    task.launched = False
    return task


def hold(task, q, n):
    q = np.asarray(q, float)
    z = np.zeros(6, np.float32)
    for _ in range(n):
        task.robot.set_arm_joints(q.astype(np.float32), z, "right")
        task.scene.step()
        if hasattr(task, "_after_step"):
            task._after_step()


def snap(task, q8, n=4):
    """Hard-set the articulation qpos then step a few frames (diagnostics only)."""
    ent = task.robot.right_entity
    q = np.asarray(q8, float).copy()
    ent.set_qpos(q)
    ent.set_qvel(np.zeros_like(q))
    for _ in range(n):
        task.scene.step()
        if hasattr(task, "_after_step"):
            task._after_step()


def ensure_home(task, home6, ee_home, tries=4, n=300, tol=0.01):
    """Drive back to home and *assert the endlink* really got there.

    Asserting on the mallet is wrong: a jam can drag the mallet inside its grip
    by ~7 cm and it never returns, so the check fails forever afterwards even
    though the arm is perfectly home.  The endlink is what the arm controls.
    """
    for _ in range(tries):
        hold(task, home6, n)
        if float(np.linalg.norm(ee_p(task) - ee_home)) < tol:
            return True
    return False


def mallet_xyz(task):
    return mallet_p(task)


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], float)


def yaw_quat(th):
    return np.array([math.cos(th / 2), 0.0, 0.0, math.sin(th / 2)], float)


def try_plan(task, ee_xyz, quat, q_start=None):
    """Plan from a fixed start qpos (default: current) to an endlink pose.

    `ee_xyz` is the FLANGE target, not the mallet target -- build it with
    hockey_frame.ee_target_for_mallet() so the wrist rotation is accounted for.
    """
    robot = task.robot
    planner = robot.right_planner
    prev = planner.planner_type
    start = (robot.right_entity.get_qpos().copy() if q_start is None
             else np.asarray(q_start, float).copy())
    try:
        planner.planner_type = "mplib_screw"
        target = robot._trans_from_gripper_to_endlink(
            [*map(float, ee_xyz), *map(float, quat)], arm_tag="right")
        res = {"status": "unplanned"}
        for step in (0.025, 0.01, 0.05):
            try:
                res = planner.planner.plan_screw(
                    target, start, qpos_step=step, time_step=task.scene.get_timestep())
            except RuntimeError as exc:
                res = {"status": str(exc)}
            if res.get("status") == "Success":
                path = np.asarray(res["position"], float)
                return True, path[-1], ""
        return False, None, str(res.get("status"))
    finally:
        planner.planner_type = prev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/dev/shm/fw/reach_scan")
    ap.add_argument("--seed", type=int, default=60000)
    ap.add_argument("--x0", type=float, default=-0.48)
    ap.add_argument("--x1", type=float, default=0.48)
    ap.add_argument("--y0", type=float, default=-0.48)
    ap.add_argument("--y1", type=float, default=0.12)
    ap.add_argument("--step", type=float, default=0.04)
    ap.add_argument("--yaws", type=int, default=4)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--settle", type=int, default=300)
    ap.add_argument("--reset", type=int, default=300,
                    help="substeps spent back at home before each cell")
    ap.add_argument("--verify-every", type=int, default=1,
                    help="0 = trust the planner, 1 = always drive the arm and measure")
    ap.add_argument("--err-tol", type=float, default=0.02,
                    help="max mallet position error (m) to accept a cell")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    task = build_env(args.seed)
    # setup_demo already parked the arm at the config homestate
    home = np.asarray(task.robot.get_right_arm_jointState()[:6], float)
    hold(task, home, 300)
    ee = np.asarray(task.robot.get_right_ee_pose(), float)
    ee_home = ee[:3].copy()
    quat0 = ee[3:7].copy()
    m0 = mallet_xyz(task)
    z_strike = float(task.surface_z + task.MALLET_HALF_HEIGHT + 0.001)
    # The planner takes an *endlink* pose; the mallet centre sits off_link below
    # it in the link frame, so each cell is converted with
    # ee_target_for_mallet(target, target_quat) -- no hardcoded dz.
    dz_ee = float(ee[2] - m0[2])   # kept only for the log line
    q_home8 = np.asarray(task.robot.right_entity.get_qpos(), float).copy()
    print("home mallet %s  z_strike %.4f  ee-mallet dz %.4f  q8 len %d  quat0 %s"
          % (np.round(m0, 3), z_strike, dz_ee, len(q_home8), np.round(quat0, 3)), flush=True)

    xs = np.arange(args.x0, args.x1 + 1e-9, args.step)
    ys = np.arange(args.y0, args.y1 + 1e-9, args.step)
    yaws = [2 * math.pi * k / max(1, args.yaws) for k in range(max(1, args.yaws))]

    ok = np.zeros((len(ys), len(xs)), bool)
    best_yaw = np.full((len(ys), len(xs)), np.nan)
    verified = np.zeros((len(ys), len(xs)), bool)
    err_map = np.full((len(ys), len(xs)), np.nan)      # mallet err (aux)
    ee_err_map = np.full((len(ys), len(xs)), np.nan)   # endlink err (gate)
    block_map = np.full((len(ys), len(xs)), np.nan)
    t0 = time.time()
    n_plan = 0
    n_ok = 0
    bad_home = 0

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            if not ensure_home(task, home, ee_home):
                bad_home += 1
                if args.verbose:
                    print("    (%.2f,%.2f) WARN home recall failed, cell unreliable"
                          % (x, y), flush=True)
            mallet_tgt = np.array([float(x), float(y), z_strike])
            for k, th in enumerate(yaws):
              for attempt in range(2):
                if ok[iy, ix]:
                    break
                q = quat_mul(yaw_quat(th), quat0)
                xyz = ee_target_for_mallet(task, mallet_tgt, q)
                good, endq, msg = try_plan(task, xyz, q, q_start=q_home8)
                n_plan += 1
                if not good:
                    continue
                if args.verify_every <= 0:
                    ok[iy, ix] = True
                    best_yaw[iy, ix] = th
                    break
                hold(task, endq, args.settle)
                err = float(np.linalg.norm(mallet_xyz(task) - mallet_tgt))
                # Gate on the ENDLINK, not the mallet: once a jam has dragged the
                # mallet inside its grip by ~7 cm the mallet reads wrong forever,
                # while the arm's own reach is unaffected.  blocked_rad() is the
                # physical "the arm could not get there" signal.
                eerr = float(np.linalg.norm(ee_p(task) - xyz))
                blk = blocked_rad(task)
                prev_b = block_map[iy, ix]
                block_map[iy, ix] = blk if np.isnan(prev_b) else max(prev_b, blk)
                pe = ee_err_map[iy, ix]
                ee_err_map[iy, ix] = eerr if np.isnan(pe) else min(pe, eerr)
                if args.verbose:
                    print("    (%.2f,%.2f) yaw %.0f plan ok  mallet %s  err %.3f"
                          % (x, y, math.degrees(th), np.round(mallet_xyz(task), 3), err),
                          flush=True)
                prev_err = err_map[iy, ix]
                err_map[iy, ix] = err if np.isnan(prev_err) else min(prev_err, err)
                verified[iy, ix] = True
                if ee_err_map[iy, ix] <= args.err_tol and block_map[iy, ix] <= 0.02:
                    ok[iy, ix] = True
                    best_yaw[iy, ix] = th
                    break
            if ok[iy, ix]:
                n_ok += 1
            done = iy * len(xs) + ix + 1
            if done % 20 == 0:
                print("  cells %d/%d | ok %d | %.0fs"
                      % (done, len(xs) * len(ys), n_ok, time.time() - t0), flush=True)

    # ---- boundaries -------------------------------------------------------
    def span(vals, flags):
        idx = [k for k, f in enumerate(flags) if f]
        return (round(float(vals[min(idx)]), 3), round(float(vals[max(idx)]), 3)) if idx else None

    rows = []
    for iy, y in enumerate(ys):
        s = span(xs, ok[iy])
        rows.append({"y": round(float(y), 3), "x_span": s,
                     "n": int(ok[iy].sum())})
    cols = []
    for ix, x in enumerate(xs):
        s = span(ys, ok[:, ix])
        cols.append({"x": round(float(x), 3), "y_span": s,
                     "n": int(ok[:, ix].sum())})

    # contiguous reachable area / centroid / extremes
    pts = np.array([[xs[ix], ys[iy]] for iy in range(len(ys)) for ix in range(len(xs))
                    if ok[iy, ix]], float)
    payload = {
        "seed": args.seed,
        "z_strike": z_strike,
        "home_mallet": m0.round(4).tolist(),
        "grid": {"xs": [round(float(v), 3) for v in xs],
                 "ys": [round(float(v), 3) for v in ys],
                 "step": args.step, "yaws": len(yaws)},
        "mask": ok.astype(int).tolist(),
        "err": [[(None if np.isnan(v) else round(float(v), 3)) for v in row]
                for row in err_map],
        "ee_err": [[(None if np.isnan(v) else round(float(v), 3)) for v in row]
                   for row in ee_err_map],
        "best_yaw_deg": [[(None if np.isnan(v) else round(math.degrees(float(v)), 1))
                          for v in row] for row in best_yaw],
        "rows": rows,
        "cols": cols,
        "n_ok": int(ok.sum()), "n_cells": int(ok.size),
        "bad_home_recalls": int(bad_home),
        "block": {"max_rad": round(float(np.nanmax(block_map)), 4)
                  if np.any(~np.isnan(block_map)) else None,
                  "med_rad": round(float(np.nanmedian(block_map)), 4)
                  if np.any(~np.isnan(block_map)) else None,
                  "n_over_0.02": int(np.nansum(block_map > 0.02))},
        "reach_area_m2": round(float(ok.sum()) * args.step * args.step, 4),
        "centroid": pts.mean(axis=0).round(3).tolist() if len(pts) else None,
        "bounds": {
            "x_min": round(float(pts[:, 0].min()), 3) if len(pts) else None,
            "x_max": round(float(pts[:, 0].max()), 3) if len(pts) else None,
            "y_min": round(float(pts[:, 1].min()), 3) if len(pts) else None,
            "y_max": round(float(pts[:, 1].max()), 3) if len(pts) else None,
        },
        "verify": {"n": int(verified.sum()),
                   "ee_err_med": round(float(np.nanmedian(ee_err_map)), 4)
                   if np.any(verified) else None,
                   "ee_err_max": round(float(np.nanmax(ee_err_map)), 4)
                   if np.any(verified) else None,
                   "mallet_err_med": round(float(np.nanmedian(err_map)), 4)
                   if np.any(verified) else None},
        "wall_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "reach.json"), "w") as fh:
        json.dump(payload, fh, indent=1)

    # ASCII map (y up)
    print("\n=== reach map  (rows=y, cols=x, #=reachable) ===", flush=True)
    header = "      " + "".join("%d" % int(round(abs(x) * 10)) if abs(x) > 0.001
                                else "|" for x in xs)
    print(header, flush=True)
    for iy in range(len(ys) - 1, -1, -1):
        line = "%+.2f  " % ys[iy] + "".join("#" if ok[iy, ix] else "." for ix in range(len(xs)))
        print(line, flush=True)
    print("\nx_span per y:", flush=True)
    for r in rows:
        print("  y=%+.2f  x %s  n=%d" % (r["y"], r["x_span"], r["n"]), flush=True)
    print("\nverify: %d cells, ee_err med %s max %s | mallet_err med %s"
          % (payload["verify"]["n"], payload["verify"]["ee_err_med"],
             payload["verify"]["ee_err_max"], payload["verify"]["mallet_err_med"]), flush=True)
    print("bounds", payload["bounds"], "area %.4f m2" % payload["reach_area_m2"],
          "| bad home recalls %d" % bad_home, flush=True)
    print("done %.1fs -> %s" % (payload["wall_s"], args.out), flush=True)


if __name__ == "__main__":
    main()
