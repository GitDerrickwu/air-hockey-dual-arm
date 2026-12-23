#!/usr/bin/env python3
"""Single source of truth for the mallet <-> flange <-> joint chain.

Why this file exists
--------------------
Three different conventions had been mixed up in our scripts:

  1. `right_plan_path` / `plan_screw` take an **endlink (flange) pose**.
     Every hockey target is a **mallet-centre pose**.  The two differ by
     0.1855 m along the tool axis at the flat-face pose (measured).
     The stock expert never hardcodes that: right before each stroke it does
       off = ee_pose.p - mallet.pose.p            # live, world frame
       plan(start + off)                           # mallet target + off
     which is only correct for the *current* wrist orientation.  The general
     form (used here) rotates a link-frame offset:

       off_link   = R(ee_q)^T @ (ee_p - mallet_p)
       ee_target  = mallet_target + R(target_q) @ off_link

     Verified: 0.8-1.1 mm mallet error at yaw 0/90/270.

  2. `get_right_arm_jointState()` returns the **commanded** joints, not the
     physics qpos.  Reading it as "actual state" hides real tracking errors
     (seen: 0.103 rad of joint-1 deficit reported as 0.000).  Use
     `actual_q(task)` when the physical pose matters.

  3. A commanded joint target can be *physically blocked* (self/table contact,
     drive torque).  `blocked_rad()` measures the gap so a plan-based "success"
     is not mistaken for "the mallet got there".
"""
import numpy as np


# ------------------------------------------------------------------ rotation
def q2m(q):
    """w,x,y,z -> 3x3 rotation matrix."""
    w, x, y, z = map(float, q)
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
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
    return np.array([np.cos(th / 2), 0.0, 0.0, np.sin(th / 2)], float)


# -------------------------------------------------------------- scene access
def mallet_p(task):
    return np.asarray(task.mallet.get_pose().p, float)


def mallet_q(task):
    return np.asarray(task.mallet.get_pose().q, float)


def ee_p(task):
    return np.asarray(task.robot.get_right_ee_pose()[:3], float)


def ee_q(task):
    return np.asarray(task.robot.get_right_ee_pose()[3:7], float)


def cmd_q(task):
    """Commanded joints (what get_right_arm_jointState reports)."""
    return np.asarray(task.robot.get_right_arm_jointState()[:6], float)


def actual_q(task):
    """Physics joints -- the truth.  Not what get_right_arm_jointState gives."""
    return np.asarray(task.robot.right_entity.get_qpos(), float)[:6].copy()


def blocked_rad(task):
    """How far the physical joints lag the last command."""
    return float(np.linalg.norm(cmd_q(task) - actual_q(task)))


# ------------------------------------------------------------- mallet <-> ee
def off_link(task):
    """Flange offset from the mallet centre, expressed in the LINK frame."""
    return q2m(ee_q(task)).T @ (ee_p(task) - mallet_p(task))


def ee_target_for_mallet(task, mallet_xyz, target_quat=None):
    """Plan target (flange pose) that puts the mallet centre on mallet_xyz."""
    q = ee_q(task) if target_quat is None else np.asarray(target_quat, float)
    off = off_link(task) if target_quat is None else None
    if off is None:
        # caller passed a different orientation: reuse the home-frame offset
        off = q2m(ee_q(task)).T @ (ee_p(task) - mallet_p(task))
    return np.asarray(mallet_xyz, float) + q2m(q) @ off


def fk_mallet(task, q6, sapien=None):
    """Planner-side FK of the mallet centre, mirroring _mallet_path."""
    planner = task.robot.right_planner.planner
    full_q = task.robot.right_entity.get_qpos().copy()
    full_q[planner.move_group_joint_indices] = np.asarray(q6, float)
    planner.pinocchio_model.compute_forward_kinematics(full_q)
    lp = planner.pinocchio_model.get_link_pose(planner.move_group_link_id)
    relative = task.robot.right_ee.child_link.entity.pose.inv() * task.mallet.pose
    root = task.robot.right_entity.pose
    world = root * sapien.Pose(np.asarray(lp.p, float), np.asarray(lp.q, float)) * relative
    return np.asarray(world.p, float)
