"""Absolute mallet-target control for the duel gym (one arm, in its own frame).

The network sees the physical state of its side and gives the mallet target directly.  The
target is a point of the arm's reachable fan, written as (depth, place inside the fan at that
depth, yaw), so every action it can output is a point the arm really reaches.

This module also holds a vectorised copy of the hand-written controller
(BaseControllerV3.ref).  It gives the network its starting behaviour by regression
(distill.py) and is the fixed opponent in evaluations; the network itself never calls it.

Frame of an arm: its goal line is y = -0.5, the far end y = 1.5, the side walls x = +-0.5;
a puck flying towards the arm has vy < 0; the arm's base is at (0.30, -0.78).
"""
import math
import os

import numpy as np

# Meeting depth, aim point and return speed are the three levers that trade coverage against
# rally stability, so they are scanned from the environment instead of being constants.
#   AH_HIT_Y         y of the line where the arm meets the puck (deeper = wider reachable fan)
#   AH_RETURN_SPEED  speed the return is aimed at (slower = easier for the opponent to return)
#   AH_AIM_X         lateral aim point at the far end
#   AH_CLIP_Y0       lower clamp of the reference in y (must follow AH_HIT_Y downwards)
HIT_Y = float(os.environ.get("AH_HIT_Y", "-0.075"))
FAR_END = 1.5
AIM_X = float(os.environ.get("AH_AIM_X", "0.0"))
READY = (0.035, -0.232)
R_EFF = 0.05 * math.cos(math.pi / 16) + 0.03            # mallet radius * cos(pi/16) + puck radius
L_STROKE = float(os.environ.get("AH_L_STROKE", "0.15"))
TAU_S = float(os.environ.get("AH_TAU_S", "0.30"))     # the sweep starts this long before contact
TAU_GATE = 1.2
RETURN_SPEED = float(os.environ.get("AH_RETURN_SPEED", "0.72"))
PUCK_R, WALL = 0.03, 0.5
BASE_CLIP = ((-0.30, 0.28), (float(os.environ.get("AH_CLIP_Y0", "-0.28")), -0.005))  # reference clamp
YAW_MAX = 1.2                                    # rad; the hand-written controller stays inside
# Pucks that cross the hit line further out than BLOCK_X are not struck but waited for on
# their path (see block_point); negative switches this off.
BLOCK_X = float(os.environ.get("BLOCK_X", "-1"))
BLOCK_T, BLOCK_MARGIN = 0.5, 0.02                # seconds after the crossing, metres inside the edge
KIN_DIM, ACT_DIM = 16, 3

# Reachable fan of the mallet, measured by driving the arm (diag_reach2.py, 2026-12-14): the
# fan is about 0.46 m wide at the hit line (y = -0.075) and widens backwards on the left only.
FAN_Y = np.array([-0.30, -0.26, -0.20, -0.14, -0.08, -0.04, -0.01])
FAN_L = np.array([-0.38, -0.38, -0.34, -0.26, -0.20, -0.12, -0.03])
FAN_R = np.array([0.24, 0.24, 0.24, 0.22, 0.20, 0.12, 0.03])
WALL_IN = WALL - PUCK_R                          # where the puck's centre meets a side wall


def _fan(y):
    """Left and right edge of the fan at depth y (arrays)."""
    y = np.clip(y, FAN_Y[0], FAN_Y[-1])
    return np.interp(y, FAN_Y, FAN_L), np.interp(y, FAN_Y, FAN_R)      # FAN_Y increases


_GRID = np.linspace(FAN_Y[0], FAN_Y[-1], 59)      # depths at which the fan edges are sampled
_GRID_L, _GRID_R = _fan(_GRID)


def to_target(a):
    """Action (place, depth, yaw), each in [-1, 1] -> mallet x, y, yaw."""
    a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
    y = FAN_Y[0] + (float(a[1]) + 1.0) * 0.5 * (FAN_Y[-1] - FAN_Y[0])
    lo, hi = _fan(np.array([y]))
    x = float(lo[0] + (float(a[0]) + 1.0) * 0.5 * float(hi[0] - lo[0]))
    return x, y, float(a[2]) * YAW_MAX


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def reflect_x(lin):
    """Lateral position of a puck that has travelled the unfolded lateral distance `lin`,
    folded back into the table by reflections on the side walls."""
    m = np.abs(lin) % (2.0 * WALL_IN)
    return np.sign(lin) * np.where(m > WALL_IN, 2.0 * WALL_IN - m, m)


def n_bounces(lin):
    return np.floor((np.abs(lin) + WALL_IN) / (2.0 * WALL_IN))


def kin_obs(px, py, vx, vy, wz, mx, my, mvx, mvy, yaw):
    """The 16 inputs of the network, all in the arm's frame, scaled to about [-1, 1]:
    puck position, velocity and spin; mallet position, velocity and yaw; then whether the puck
    is approaching, how long it needs to the hit line, where it crosses it (straight line and
    with reflections on the side walls), how many reflections, and its speed."""
    appr = vy < -0.05
    if appr:
        tau = min(max((HIT_Y - py) / vy, 0.0), 2.0)
        lin = px + vx * tau
        bx = float(reflect_x(lin))
        nb = min(int(n_bounces(lin)), 3)
    else:
        tau, lin, bx, nb = 2.0, 0.0, 0.0, 0
    return np.array([px / 0.5, py - 0.5, vx / 2.0, vy / 2.0, wz / 12.0,
                     (mx - 0.01) / 0.29, (my + 0.14) / 0.1375, mvx / 1.6, mvy / 1.6, yaw / math.pi,
                     1.0 if appr else 0.0, tau / 2.0, lin / 0.5, bx / 0.5, nb / 3.0,
                     math.hypot(vx, vy) / 2.0], dtype=np.float32)


def puck_from_obs(o):
    """Puck position and velocity that kin_obs wrote into the first four inputs."""
    o = np.asarray(o, dtype=np.float64)
    return o[..., 0] * 0.5, o[..., 1] + 0.5, o[..., 2] * 2.0, o[..., 3] * 2.0


def base_ref(px, py, vx, vy):
    """Vectorised BaseControllerV3.ref for approaching and non-approaching pucks alike.
    Returns reference x, y, yaw and a phase code (0 wait/recover, 1 approach, 2 strike)."""
    return base_ref_p(px, py, vx, vy, HIT_Y, AIM_X, RETURN_SPEED, BASE_CLIP)


def base_ref_p(px, py, vx, vy, hit_y, aim_x, ret_speed, clip=None):
    """base_ref with the three levers passed in, broadcastable per sample.

    hit_y     the y of the meeting line (metres, negative is close to the own goal)
    aim_x     the lateral point aimed at on the far end
    ret_speed the puck speed the return is aimed at
    clip      ((x_lo, x_hi), (y_lo, y_hi)) of the reference; None = follow hit_y by -0.10
    """
    px, py, vx, vy, hit_y, aim_x, ret_speed = (
        np.asarray(v, dtype=np.float64) for v in (px, py, vx, vy, hit_y, aim_x, ret_speed))
    px, py, vx, vy, hit_y, aim_x, ret_speed = np.broadcast_arrays(
        px, py, vx, vy, hit_y, aim_x, ret_speed)
    if clip is None:
        cxl, cxh = BASE_CLIP[0]
        cyl = np.asarray(hit_y, dtype=np.float64) - 0.10
        ch = BASE_CLIP[1][1]
    else:
        (cxl, cxh), (cyl, ch) = clip
    speed = np.hypot(vx, vy)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.where(vy < -0.05, (hit_y - py) / vy, np.inf)
    fin = np.isfinite(tau)
    ok = (vy < -0.05) & fin & (tau > 0) & (tau <= TAU_GATE) & (speed >= 0.02)
    ix = np.clip(px + vx * np.where(fin, tau, 0.0), -0.42, 0.42)
    gx, gy = aim_x - ix, FAR_END - hit_y
    gn = np.hypot(gx, gy)
    nx, ny = gx / gn * ret_speed - vx, gy / gn * ret_speed - vy
    nn = np.hypot(nx, ny)
    ok &= nn > 1e-6
    safe = np.where(nn > 1e-6, nn, 1.0)
    nx, ny = nx / safe, ny / safe
    cx, cy = ix - R_EFF * nx, hit_y - R_EFF * ny
    sx, sy = cx - (L_STROKE / 2) * nx, cy - (L_STROKE / 2) * ny
    strike = ok & (tau <= TAU_S)
    u = np.clip((TAU_S - np.where(fin, tau, TAU_S)) / TAU_S, 0.0, 1.0)
    sweep = (L_STROKE / 2) * (1.0 - np.cos(np.pi * u))
    rx = np.clip(np.where(strike, sx + nx * sweep, sx), cxl, cxh)
    ry = np.clip(np.where(strike, sy + ny * sweep, sy), cyl, ch)
    yaw = _wrap(np.arctan2(ny, nx) - np.pi / 2)
    rx, ry, yaw = np.where(ok, rx, READY[0]), np.where(ok, ry, READY[1]), np.where(ok, yaw, 0.0)
    return rx, ry, yaw, np.where(ok, np.where(strike, 2, 1), 0)


def project(x, y):
    """The point of the fan nearest to (x, y); the point itself when it lies inside."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    lo, hi = _fan(y)
    inside = (y >= FAN_Y[0]) & (y <= FAN_Y[-1]) & (x >= lo) & (x <= hi)
    cand_x = np.clip(x[..., None], _GRID_L, _GRID_R)      # clamped into the fan at every depth
    d = (cand_x - x[..., None]) ** 2 + (_GRID - y[..., None]) ** 2
    best = np.argmin(d, axis=-1)
    return (np.where(inside, x, np.take_along_axis(cand_x, best[..., None], axis=-1)[..., 0]),
            np.where(inside, y, _GRID[best]))


def to_action(x, y, yaw):
    """Mallet x, y (inside the fan) and yaw -> action (place, depth, yaw), each in [-1, 1]."""
    x, y = np.broadcast_arrays(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    lo, hi = _fan(y)
    place = np.clip(2.0 * (x - lo) / np.maximum(hi - lo, 1e-6) - 1.0, -1.0, 1.0)
    depth = np.clip(2.0 * (y - FAN_Y[0]) / (FAN_Y[-1] - FAN_Y[0]) - 1.0, -1.0, 1.0)
    return np.stack([place, depth, np.clip(yaw, -YAW_MAX, YAW_MAX) / YAW_MAX], axis=-1)


def block_point(px, py, vx, vy, tau):
    """Where to wait for a puck that crosses the hit line far out: the last point of its path
    (a straight line reflected on the side walls) that lies inside the arm's reach, at most
    BLOCK_T seconds after the crossing.  Returns x, y and whether there is such a point."""
    t = np.maximum(tau, 0.0)[:, None] + np.arange(0.0, BLOCK_T + 1e-9, 0.02)[None, :]
    x = reflect_x(px[:, None] + vx[:, None] * t)
    y = py[:, None] + vy[:, None] * t
    lo, hi = _fan(y)
    inside = (y <= -0.03) & (y >= -0.29) & (x >= lo + BLOCK_MARGIN) & (x <= hi - BLOCK_MARGIN)
    last = inside.shape[1] - 1 - np.argmax(inside[:, ::-1], axis=1)
    return (np.take_along_axis(x, last[:, None], axis=1)[:, 0], np.take_along_axis(y, last[:, None], axis=1)[:, 0],
            inside.any(axis=1))


def base_action(px, py, vx, vy):
    """Action that puts the mallet where the hand-written controller wants it.  Its reference
    often lies outside the arm's reach; it is then replaced by the nearest reachable point.
    With BLOCK_X >= 0, pucks crossing far out are blocked on their path instead."""
    rx, ry, yaw, phase = base_ref(px, py, vx, vy)
    act = to_action(*project(rx, ry), yaw)
    if BLOCK_X >= 0:
        px, py, vx, vy = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (px, py, vx, vy))
        with np.errstate(divide="ignore", invalid="ignore"):
            tau = np.where(vy < -0.05, (HIT_Y - py) / vy, np.inf)
        use = (phase > 0) & np.isfinite(tau)
        cross = reflect_x(px + vx * np.where(np.isfinite(tau), tau, 0.0))
        use &= np.abs(cross) > BLOCK_X
        if use.any():
            bx, by, has = block_point(px[use], py[use], vx[use], vy[use], tau[use])
            sub = act[use]
            sub[has] = to_action(bx[has], by[has], np.zeros_like(bx[has]))
            act[use] = sub
    return act


def base_action_p(px, py, vx, vy, hit_y, aim_x, ret_speed):
    """base_action with the three levers given per sample (no far-crossing block).

    This is the hand-written controller turned into a parametric policy: the levers can be a
    function of the puck state, which is what rl_teacher.py learns.
    """
    rx, ry, yaw, _ = base_ref_p(px, py, vx, vy, hit_y, aim_x, ret_speed)
    x, y = project(rx, ry)
    return to_action(x, y, yaw)


def base_from_obs(o):
    """The hand-written controller as a policy for the 'kin' observation."""
    return base_action(*puck_from_obs(o)).astype(np.float64)


def fan_xy(a):
    """Batch of actions -> mallet x, y (used to turn action errors into centimetres)."""
    a = np.clip(np.asarray(a, dtype=np.float64), -1.0, 1.0)
    y = FAN_Y[0] + (a[..., 1] + 1.0) * 0.5 * (FAN_Y[-1] - FAN_Y[0])
    lo, hi = _fan(y)
    return lo + (a[..., 0] + 1.0) * 0.5 * (hi - lo), y
