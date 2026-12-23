"""duel_v8.py -- two-arm duel controller: no wrist flip, bank shots, dead-puck recovery.

Three changes over duel_v7:

1. ONE controller drives BOTH arms.
   The official left-arm return reads the mallet yaw with a ZYX Euler
   decomposition (`t3d.euler.quat2euler(q)[2]`). Near pitch +-90 deg that is
   gimbal-locked and returns a meaningless yaw, so `face = round((angle-yaw)/step-.5)`
   lands on an arbitrary facet and the correction becomes up to +-180 deg. The IK
   then has to roll the wrist half a turn to reach it -- the flipped wrist seen in
   the recording. We use a matrix-based yaw (no Euler) for both arms, so the
   correction is bounded by half a facet (11.25 deg) by construction, and the
   wrist never has to roll.

2. Bank shots. A closed-form one-bounce aim: with board restitution e the puck
   leaves the board along (-e*dx, dy), so aiming at the mirrored goal image gives
   the wall aim point in closed form (see `bank_dir`). Measured on this rink:
   WALL_X 0.428 m (puck centre), e 0.44 -- not the 0.8 in the yml.

3. Dead-puck recovery. A stalled puck no longer ends the rally: the arm that owns
   that half pokes it back. Whiffs also continue the rally (bounded).

usage: python duel_v8.py <n_matches> <seed0> <tag> [record]
env:   BANK BANK_EVERY STALL MAX_RECOVER MAX_WHIFF SETTLE_T WALL_X BOARD_E TRACE
"""
import os, sys, json, math, time

PKG = "/data/<USER>/robotwin_env/DuelFull/AUBO_i5H_AirHockey"
OUT = "/data/<USER>/smallnet_v3"
os.chdir(PKG)
sys.path.insert(0, PKG)
sys.path.insert(0, "/data/<USER>/robotwin_env")
import sapien_patch  # noqa: F401
import sapien
import numpy as np
import transforms3d as t3d
import yaml

N_MATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 1
SEED0 = int(sys.argv[2]) if len(sys.argv) > 2 else 70010
TAG = sys.argv[3] if len(sys.argv) > 3 else "v8"
RECORD = len(sys.argv) > 4 and sys.argv[4] == "record"

KAPPA = float(os.environ.get("KAPPA", "1.215"))
SETTLE_T = float(os.environ.get("SETTLE_T", "0.26"))
SETTLE_MAX = float(os.environ.get("SETTLE_MAX", "0.60"))
AIM_X = float(os.environ.get("AIM_X", "0.0"))
MAX_RETURNS = int(os.environ.get("MAX_RETURNS", "40"))
TRACE = int(os.environ.get("TRACE", "0"))

WALL_X = float(os.environ.get("WALL_X", "0.428"))     # puck centre at the board
BOARD_E = float(os.environ.get("BOARD_E", "0.44"))    # measured lateral restitution
BANK = int(os.environ.get("BANK", "1"))
BANK_EVERY = int(os.environ.get("BANK_EVERY", "4"))
BANK_MIN_X = float(os.environ.get("BANK_MIN_X", "0.0"))
AIM_SPREAD = float(os.environ.get("AIM_SPREAD", "0.05"))
BANK_MAX_REQ = float(os.environ.get("BANK_MAX_REQ", "1.70"))

STALL = float(os.environ.get("STALL", "0.18"))
STALL_ANG = float(os.environ.get("STALL_ANG", "0.12"))   # |vy| below this = drifting sideways
STALL_TOTAL = float(os.environ.get("STALL_TOTAL", "0.45"))
# Measured mallet reach along y: right [-0.48, 0.04], left [0.96, 1.48].
# A puck that dies between the two bands is out of reach for BOTH arms.
RIGHT_REACH = float(os.environ.get("RIGHT_REACH", "0.06"))
LEFT_REACH = float(os.environ.get("LEFT_REACH", "0.94"))
MAX_RESET = int(os.environ.get("MAX_RESET", "12"))
MAX_WHIFF = int(os.environ.get("MAX_WHIFF", "2"))
MAX_ABORT = int(os.environ.get("MAX_ABORT", "6"))
MAX_RECOVER = int(os.environ.get("MAX_RECOVER", "8"))
MAX_REC_MISS = int(os.environ.get("MAX_REC_MISS", "3"))
MAX_STROKE_SPEED = float(os.environ.get("MAX_STROKE_SPEED", "0.95"))
PUSH_GAP = float(os.environ.get("PUSH_GAP", "0.02"))     # mallet face to puck surface
PUSH_EDGE = float(os.environ.get("PUSH_EDGE", "0.022"))  # keep the mallet this far inside
PUSH_THROUGH = float(os.environ.get("PUSH_THROUGH", "0.06"))
PUSH_RAMP = float(os.environ.get("PUSH_RAMP", "2.0"))
PUSH_SPEED = float(os.environ.get("PUSH_SPEED", "0.40"))  # slow enough that the arm tracks it
TAIL_DECEL = float(os.environ.get("TAIL_DECEL", "0.45"))
# ---- block ----------------------------------------------------------------
# A stroke costs positioning + SETTLE_T wrist settle + strike; a block costs the
# positioning only.  Measured: parked mallet returns 0.24-0.49 m/s, a 6 cm brace
# 0.41-0.67 m/s, both reversed into the opponent half, and the return direction
# is set by the facet rather than by a timed contact -- which is exactly what a
# fast, laterally drifting puck takes away from a swing.
BLOCK_V = float(os.environ.get("BLOCK_V", "0"))          # 0 = only on stroke failure
BLOCK_YS = tuple(float(x) for x in os.environ.get("BLOCK_YS", "0.08,0.12,0.16,0.20,0.24").split(","))
BLOCK_BRACE = float(os.environ.get("BLOCK_BRACE", "0.45"))
BLOCK_LEN = float(os.environ.get("BLOCK_LEN", "0.06"))
BLOCK_LEAD = float(os.environ.get("BLOCK_LEAD", "0.14"))
BLOCK_SETTLE = float(os.environ.get("BLOCK_SETTLE", "0.55"))
BLOCK_MARGIN = float(os.environ.get("BLOCK_MARGIN", "0.22"))
BLOCK_TMAX = float(os.environ.get("BLOCK_TMAX", "0.70"))
BLOCK_ROLL = float(os.environ.get("BLOCK_ROLL", "0.70"))
# Auto gate: block only when a swing would arrive late. The stroke costs
# (positioning + SETTLE_T wrist settle + strike); a block costs the positioning
# only, so it buys back ~0.55 s of puck flight time at the price of a weaker
# return. That trade is only worth it when the swing physically cannot make it.
BLOCK_AUTO = int(os.environ.get("BLOCK_AUTO", "1"))
BLOCK_SLACK = float(os.environ.get("BLOCK_SLACK", "0.03"))   # margin a swing needs
STRIKE_TIME = float(os.environ.get("STRIKE_TIME", "0.22"))   # compressible strike
# A puck that will hit a board before our strike line cannot be met on the
# straight-line intercept `geometry()` computes, so the arm parks until the
# bounce instead of swinging at a phantom point.
WAIT_MAX_S = float(os.environ.get("WAIT_MAX_S", "3.00"))
PUCK_CLEAR = float(os.environ.get("PUCK_CLEAR", "0.032"))
MIN_LEG_S = float(os.environ.get("MIN_LEG_S", "0.35"))
POKE_MAX_V = float(os.environ.get("POKE_MAX_V", "0.60"))
MAX_CLEAR = int(os.environ.get("MAX_CLEAR", "6"))
MAX_RALLY_S = float(os.environ.get("MAX_RALLY_S", "120"))  # per-episode watchdog


FACE_STEP = math.tau / 16.0
INRADIUS = math.cos(math.pi / 16.0)
MID_Y = 0.5
GOAL_MOUTH = 0.11

CAM_POS = np.array([float(x) for x in os.environ.get("CAM_POS", "1.95,-1.25,2.35").split(",")])
CAM_TGT = np.array([float(x) for x in os.environ.get("CAM_TGT", "0.00,0.10,0.78").split(",")])
VID_EVERY = int(os.environ.get("VID_EVERY", "5"))
VID_FPS = int(os.environ.get("VID_FPS", "50"))
VID_DIR = os.environ.get("VID_DIR", OUT + "/demo_duel3")
VID_W, VID_H = 1200, 900


# ---------------------------------------------------------------- incoming legs
def leg_info(p, v, hit_y, wall_x=None):
    """Where and when the straight leg meets the strike line, and whether it
    stays inside the boards on the way.

    `geometry()` interpolates the intercept as `arrival = (hit_y - p[1]) / v[1]`
    -- pure straight line.  Fed a puck that is about to bank off a board, that
    formula returns intercepts like x = -2.6 m; the arm then plans a stroke to a
    point the puck never visits, whiffs, and the rally loses a beat.  This is the
    check that was missing: a leg is only playable when the puck actually gets to
    the strike line without touching a board first.
    """
    wall_x = WALL_X if wall_x is None else wall_x
    vy = float(v[1])
    if abs(vy) < 1e-6:
        return None
    t = (hit_y - float(p[1])) / vy
    if t <= 0.0:
        return None
    x = float(p[0]) + float(v[0]) * t
    clear = abs(x) <= wall_x - PUCK_CLEAR
    return {"t": t, "x": x, "clear": clear}


def leg_clear(p, v, hit_y, min_t=0.0, wall_x=None):
    info = leg_info(p, v, hit_y, wall_x)
    if info is None:
        return False
    return info["clear"] and info["t"] >= min_t


def decide(p, v, near_hit, min_t=None):
    """Who plays this puck, and can they actually meet it?

    Returns (action, tag, hit_y) with action in {"shot", None}.

    The stock controller asked only "which half is the puck in", then handed it
    to that arm and let `geometry()` extrapolate a straight-line intercept.  Two
    things were missing:

      * a puck that is about to bank off a board has no valid linear intercept
        (the extrapolation leaves the rink, x = -2.6 m has been observed), so
        the stroke must wait until the rebound has happened;
      * a puck that just rebounded off the board behind us is travelling away
        from us and cannot be met by this arm at all -- the mallet would have to
        cross the puck's own path to get behind it, and it only shoves the puck
        back into the board.  That ball belongs to the far arm.
    """
    min_t = MIN_LEG_S if min_t is None else min_t

    def leg(tag):
        hy = near_hit if tag == "right" else 1.0 - near_hit
        info = leg_info(p, v, hy)
        if info is None or not info["clear"] or info["t"] < min_t:
            return None
        return "shot", tag, hy

    if float(v[1]) < -0.02:                        # coming at us
        return leg("right") or (None, None, None)
    if float(p[1]) <= RIGHT_REACH + 0.04:          # leaving our band: hands off
        return None, None, None
    return leg("left") or (None, None, None)


def predict_cross(p, v, hit_y, horizon=8.0, dt=0.002, rest=None, wall_x=None):
    """Reflection-aware estimate of when the puck will cross `hit_y` (or None).

    Boards keep the tangential component and scale the normal one by the
    measured restitution, which is what the rink actually does.  Used only for
    reporting/diagnostics: the control decision is made by re-reading the puck
    each step rather than trusting a long prediction.
    """
    rest = BOARD_E if rest is None else rest
    wall_x = WALL_X if wall_x is None else wall_x
    x, y = float(p[0]), float(p[1])
    vx, vy = float(v[0]), float(v[1])
    if abs(vy) < 1e-3:
        return None
    want_down = (hit_y - y) < 0
    t = 0.0
    for _ in range(int(horizon / dt)):
        x += vx * dt
        y += vy * dt
        t += dt
        if x > wall_x:
            x, vx = 2 * wall_x - x, -vx * rest
        elif x < -wall_x:
            x, vx = -2 * wall_x - x, -vx * rest
        if y > 1.47:
            y, vy = 2 * 1.47 - y, -vy * rest
        elif y < -0.47:
            y, vy = -2 * 0.47 - y, -vy * rest
        if want_down and vy < 0 and y <= hit_y:
            return {"t": t, "x": x, "speed": math.hypot(vx, vy)}
        if (not want_down) and vy > 0 and y >= hit_y:
            return {"t": t, "x": x, "speed": math.hypot(vx, vy)}
    return None


def wrap(a):
    return (a + math.pi) % math.tau - math.pi


def body_yaw(q):
    """Yaw about world z from the rotation matrix -- no Euler, no gimbal lock."""
    R = t3d.quaternions.quat2mat(np.asarray(q, float))
    best_h, best = -1.0, 0.0
    for j in (0, 1):
        u = R[:, j]
        h = math.hypot(float(u[0]), float(u[1]))
        if h > best_h:
            best_h, best = h, math.atan2(float(u[1]), float(u[0]))
    return best


def ramp_path(path, dt, power=2.0):
    """Sample the stroke on a quadratic clock so it starts from rest.

    Right behind the puck there is no room to wind up, so the mallet cannot be
    up to full speed at t=0. Spacing the samples this way makes the commanded
    speed grow from zero and the puck gets pushed rather than tapped.
    """
    n = len(path["position"])
    if n < 4:
        return path
    src = (np.arange(n) / float(n - 1)) ** power * (n - 1)
    idx = np.arange(n)
    out = {}
    for key in ("position", "velocity"):
        arr = np.asarray(path[key], float)
        out[key] = np.stack([np.interp(src, idx, arr[:, j]) for j in range(arr.shape[1])], axis=1)
    out["velocity"] = np.gradient(out["position"], axis=0) / dt
    return out


def wrap_execute(task):
    """Stock _execute, but the tail played after the hit is re-timed slower.

    FK of the planned tail is 0.750 m while the measured mallet is 0.841 m: the
    arm cannot follow the stroke speed once the puck is gone, and the pose it
    overshoots into is what reads as "the arm is up in the air". Only the
    leftovers after contact are slowed, so the impact is untouched.
    """
    base = task._execute

    def execute(tag, path, release_on_hit=False):
        if not release_on_hit or TAIL_DECEL > 0.999:
            return base(tag, path, release_on_hit)
        hits_before = len(task.hits)
        for i, (q, v) in enumerate(zip(path['position'], path['velocity'])):
            task._command(tag, q, v)
            task._step()
            if len(task.hits) > hits_before and task.hits[-1]['player'] == tag:
                # Stop the stroke here and walk home on a slow path. Playing the
                # leftover follow-through at stroke speed is what the servo
                # cannot track (planned 0.750 m, measured mallet 0.841 m).
                task._command(tag, q, np.zeros(6))
                task._queue_recovery(tag)
                return
        task._command(tag, path['position'][-1], np.zeros(6))

    return execute


def retime_path(path, scale):
    """Re-time a dense joint path by `scale` (1.0 keeps the original timing).

    The stroke is executed open loop, so the contact instant is fixed by the
    trajectory clock. For a stroke that meets the puck at an angle, a few ms of
    trigger error rotates the contact normal by several degrees -- enough to turn
    a bank shot into a glancing blow. Rescaling the path lets us land the contact
    exactly where the trigger evaluation says the puck will be.
    """
    n = len(path['position'])
    src = np.arange(n) / float(scale)
    idx = np.arange(n)
    out = {}
    for key in ('position', 'velocity'):
        arr = np.asarray(path[key], float)
        out[key] = np.stack([np.interp(src, idx, arr[:, j]) for j in range(arr.shape[1])], axis=1)
    out['velocity'] = out['velocity'] / float(scale)
    return out


class Recorder:
    """Transparent scene proxy: one rendered frame every `every` physics steps."""

    def __init__(self, scene, cam, writer, every):
        self._s, self.cam, self.w, self.every, self.i = scene, cam, writer, every, 0

    def __getattr__(self, k):
        return getattr(self._s, k)

    def step(self):
        self._s.step()
        self.i += 1
        if self.i % self.every == 0:
            self._s.update_render()
            self.cam.take_picture()
            img = (np.clip(self.cam.get_picture("Color")[..., :3], 0, 1) * 255).astype("uint8")
            self.w.append_data(img)


def add_camera(task):
    import sapien
    cam = task.scene.add_camera("duel_overview", VID_W, VID_H, 0.80, 0.05, 20)
    pos = CAM_POS.copy()
    fwd = CAM_TGT - pos
    fwd /= np.linalg.norm(fwd)
    lft = np.cross([0.0, 0.0, 1.0], fwd)
    lft /= np.linalg.norm(lft)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = fwd, lft, np.cross(fwd, lft), pos
    cam.entity.set_pose(sapien.Pose(m))
    return cam


class Controller:
    def __init__(self, task):
        self.task = task
        self.stats = []
        self.traces = []
        self.shot = 0
        self.aborts = 0
        self.last = {}

    # ---------------- facet alignment (matrix yaw, bounded by half a facet) ----
    @staticmethod
    def facet_delta(angle, mallet_q):
        m_yaw = body_yaw(mallet_q)
        k = round((angle - m_yaw) / FACE_STEP - 0.5)
        m_target = angle - (k + 0.5) * FACE_STEP
        return wrap(m_target - m_yaw)

    @staticmethod
    def apply_delta(delta, ee_quat):
        return t3d.quaternions.qmult(t3d.euler.euler2quat(0, 0, delta),
                                     np.asarray(ee_quat, float))

    @staticmethod
    def roll_excursion(q_now, path):
        q = np.asarray(path['position'], float)
        d0 = max(abs(wrap(q[0][j] - q_now[j])) for j in (3, 4, 5))
        d1 = max(abs(wrap(q[-1][j] - q_now[j])) for j in (3, 4, 5))
        return float(max(d0, d1))

    # ---------------- aim selection -------------------------------------------
    def bank_dir(self, c, gx, gy, sign):
        """One-bounce aim at the mirrored goal image.

        Incoming direction (dx, dy); board at x = +-WALL_X. After the bounce the
        puck travels along (-e*dx, dy). Solving the two legs for the slope
        u = dy/dx gives  u = e*dy_goal / (B + e*A)  with A = xw-cx, B = xw-gx.
        Returns (unit direction from the puck, wall hit y) or None.
        """
        best = None
        for wall in (1.0, -1.0):
            xw = wall * WALL_X
            A, B = xw - c[0], xw - gx
            if A * B <= 1e-6:
                continue
            dy = gy - c[1]
            if dy * sign <= 0.05:
                continue
            den = B + BOARD_E * A
            if abs(den) < 1e-6:
                continue
            u = BOARD_E * dy / den
            s = math.copysign(1.0, A)
            d = np.array([s, u * s], float)
            d /= np.linalg.norm(d)
            if sign * d[1] < 0.25:                 # must still make progress to goal
                continue
            if abs(d[0]) < 0.18:                   # too square to the board
                continue
            yq = c[1] + u * A
            if not (self.task.near_end + 0.16 < yq < self.task.far_end - 0.16):
                continue
            score = -abs(yq - gy)
            if best is None or score > best[0]:
                best = (score, d, yq)
        return None if best is None else (best[1], best[2])

    def aim_dir(self, c, sign, goal_y, mode, gx):
        if mode == "bank":
            return self.bank_dir(c, gx, goal_y, sign)
        if mode == "safe":                          # opponent half centre: keep it alive
            g = np.array([0.0, 0.5 * (goal_y + MID_Y)])
        elif mode == "recover_safe":                # square poke, no goal attempt
            if abs(c[0]) > 0.34:
                # resting on the board: the mallet cannot get outside it,
                # so shove the puck along the wall instead of inwards
                g = np.array([0.55 * c[0], goal_y])
            else:
                g = np.array([0.30 * sign, 0.5 * (goal_y + MID_Y)])
        else:
            g = np.array([gx, goal_y])
        d = g - np.asarray(c, float)[:2]
        n = np.linalg.norm(d)
        if n < 1e-6:
            return None
        return d / n, None

    def pick_mode(self, c, sign, goal_y, recover, gx, v=None):
        if recover:
            return "aim"
        if BANK and self.shot % BANK_EVERY == BANK_EVERY - 1 and abs(c[0]) >= BANK_MIN_X:
            r = self.bank_dir(c, gx, goal_y, sign)
            if r:
                aim = r[0]
                if v is not None:
                    # A bank stroke deflects the puck by >30 deg, which costs a lot
                    # of normal mallet speed. Skip it when the arm cannot deliver.
                    des = np.array([aim[0], aim[1], 0.0]) * self.task.return_speed
                    nn = des - v
                    nn[2] = 0.0
                    nn /= max(np.linalg.norm(nn), 1e-6)
                    req = float(np.dot(v, nn) + np.linalg.norm(des - v) / KAPPA)
                    if req > BANK_MAX_REQ:
                        return "aim"
                return "bank"
        return "aim"

    def geometry(self, p, v, sign, hit_y, goal_y, recover, mode=None, gx=0.0):
        task = self.task
        if recover:
            intercept = np.array(p, float)
        else:
            # The puck is re-measured after the settle, by which time it may have
            # bounced off the far end and be drifting: extrapolating that with
            # p + v*((hit_y-p[1])/v[1]) blows up (observed intercept x = -2.6 m).
            if abs(float(v[1])) < 0.10:
                return None
            arrival = (hit_y - p[1]) / v[1]
            if not (0.0 < arrival < 2.0):
                return None
            intercept = np.array(p, float) + np.asarray(v, float) * arrival
            # A puck carrying lateral speed extrapolates past the side board.
            # Planning that point raises the shoulder 91 deg to reach above the
            # rink, and the arm then stays parked up there. The prediction is
            # invalid anyway (the puck bounces first), so decline the stroke.
            if abs(float(intercept[0])) > WALL_X - 0.05:
                return None
        intercept[2] = task.surface_z + task.MALLET_HALF_HEIGHT + .001
        if mode is None:
            mode = self.pick_mode(intercept, sign, goal_y, recover, gx, v)
        r = self.aim_dir(intercept, sign, goal_y, mode, gx)
        if r is None:
            return None
        aim, yq = r
        desired = np.array([aim[0], aim[1], 0.0], float) * task.return_speed
        normal = desired - np.asarray(v, float)
        normal[2] = 0.0
        nn = np.linalg.norm(normal)
        if nn < 1e-6:
            return None
        normal /= nn
        return intercept, desired, normal, math.atan2(normal[1], normal[0]), mode, yq

    def _home(self, tag):
        """Send the arm back to its ready pose, with an RRT fallback.

        `_queue_recovery` only tries the screw planner and gives up silently, so a
        block that parks the mallet across the table can leave the arm in a
        configuration the next stroke cannot plan out of (observed: recover then
        dies with 'no reachable pre-stroke pose').
        """
        task = self.task
        robot, mallet = task.robot.players[tag], task.mallets[tag]
        off = np.asarray(robot.get_right_ee_pose()[:3]) - mallet.pose.p
        quat = robot.right_ee.child_link.entity.pose.q
        tgt = task._ready_center(tag) + off
        for fb in (False, True):
            try:
                path = task._resample(tag, task._plan(tag, tgt, quat, fallback=fb), 99)
            except RuntimeError:
                continue
            task.background_paths[tag] = {'path': path, 'index': 0, 'kind': 'recovery'}
            return True
        return False

    # ---------------- block: park the mallet on the puck's line ---------------
    def block(self, tag, p, v, sign, hit_y, goal_y):
        task = self.task
        dt = task.scene.get_timestep()
        robot, mallet = task.robot.players[tag], task.mallets[tag]
        radius = task.MALLET_RADIUS * INRADIUS + task.PUCK_RADIUS
        v = np.asarray(v, float)
        if abs(float(v[1])) < 0.08:
            return None
        cands = []
        q_now = np.asarray(robot.get_right_arm_jointState()[:6], float)
        for off in BLOCK_YS:
            y_b = hit_y - sign * off          # deeper than the strike line = more flight time
            g = self.geometry(p, v, sign, y_b, goal_y, False, "aim", 0.0)
            if g is None:
                continue
            intercept, desired, normal, angle, mode, _ = g
            start = np.asarray(intercept, float) - radius * normal
            start[2] = task.surface_z + task.MALLET_HALF_HEIGHT + .001
            ee_q = robot.right_ee.child_link.entity.pose.q
            offv = np.asarray(robot.get_right_ee_pose()[:3]) - mallet.pose.p
            d0 = self.facet_delta(angle, mallet.pose.q)
            quat = self.apply_delta(d0, ee_q)
            try:
                path = task._plan(tag, start + offv, quat)
            except RuntimeError:
                continue
            t_park = len(path["position"]) * dt
            t_arr = (y_b - float(p[1])) / float(v[1])
            margin = t_arr - t_park - BLOCK_MARGIN
            if margin <= 0 or t_park > BLOCK_TMAX:
                continue
            # Parking across the table can land the wrist in a configuration the
            # next stroke has to unwind -- that is the 2.9 rad wrist flip seen
            # when the block was first switched on.
            roll = self.roll_excursion(q_now, path)
            if roll > BLOCK_ROLL:
                continue
            cands.append((margin, t_park, y_b, intercept, normal, path, d0, roll))
        if not cands:
            return None
        margin, t_park, y_b, intercept, normal, path, d0, roll = max(cands, key=lambda r: r[0])

        task.phase = '%s_block' % tag
        task._execute(tag, task._resample(tag, path, 99))
        q_hold = np.asarray(path['position'][-1], float)
        park = np.asarray(intercept, float) - radius * normal
        # Command the PLANNED final joints while waiting, not the measured ones:
        # the position servo trails by several cm, so freezing on the measured
        # pose parks the mallet short of the line and every angled block becomes
        # a glancing hit.
        v_now = float(np.abs(task.puck_physics.linear_velocity[1]))
        t_wait = min(BLOCK_SETTLE, max(0.0, (y_b - float(task.puck.pose.p[1])) / max(v_now, .05) - BLOCK_LEAD))
        for _ in range(int(round(t_wait / dt))):
            task._command(tag, q_hold, np.zeros(6))
            task._step()
            if task.winner:
                break
        n_hits_before = len(task.hits)
        if BLOCK_BRACE > 0 and not task.winner:
            ee_q = robot.right_ee.child_link.entity.pose.q
            offv = np.asarray(robot.get_right_ee_pose()[:3]) - mallet.pose.p
            tgt = np.asarray(park, float) + BLOCK_LEN * np.asarray(normal, float)
            tgt[2] = park[2]
            try:
                bp = ramp_path(task._plan(tag, tgt + offv, ee_q), dt, 2.0)
                task._execute(tag, bp)
                q_hold = np.asarray(bp['position'][-1], float)
            except RuntimeError:
                pass
        exit_reason = "timeout"
        for _ in range(600):
            if task.winner or len(task.hits) > n_hits_before:
                exit_reason = "contact"
                break
            pp, vv = task.puck.pose.p, task.puck_physics.linear_velocity
            if abs(float(vv[1])) < 0.06:
                exit_reason = "puck_slow"
                break
            if (y_b - float(pp[1])) / float(vv[1]) < -0.08:
                exit_reason = "passed"
                break
            task._command(tag, q_hold, np.zeros(6))
            task._step()
        hit = task.hits[-1] if len(task.hits) > n_hits_before else None
        self._home(tag)
        self.stats.append({'tag': tag, 'mode': 'block', 'recover': False,
                           'facet_delta_plan': round(math.degrees(d0), 2),
                           'facet_delta_final': 0.0, 'roll_plan': round(float(roll), 3),
                           'roll_strike': 0.0,
                           'length': 0.0, 'required': round(BLOCK_BRACE, 3),
                           'push': False, 'bank_yq': round(float(y_b), 3)})
        self.shot += 1
        self.last = {'tag': tag, 'mode': 'block', 'recover': False, 'hit': hit is not None}
        print('%s: BLOCK y=%.2f margin=%.2f t_park=%.2f -> %s'
              % (tag, y_b, margin, t_park, 'hit' if hit else exit_reason), flush=True)
        return True if hit is not None else "abort"

    # ---------------- one stroke ----------------------------------------------
    def __call__(self, tag="right", recover=False, mode=None):
        task = self.task
        dt = task.scene.get_timestep()
        while tag in task.background_paths and not task.winner:
            task._step()
        robot, mallet = task.robot.players[tag], task.mallets[tag]
        sign = 1.0 if tag == "right" else -1.0
        near_hit = -.075 - (task.stroke_length - .10) / 2
        hit_y = near_hit if tag == "right" else 1.0 - near_hit
        goal_y = task.far_end if tag == "right" else task.near_end

        p = task.puck.pose.p.copy()
        v = task.puck_physics.linear_velocity.copy()
        if not np.all(np.isfinite(v)):
            raise RuntimeError("%s: non-finite puck state" % tag)
        # Only absurd states: the rink runs to y~1.5 (left blocks park at 1.41), so a
        # 1.30 bound clipped legitimate deep play and cost 8 returns on every seed.
        if abs(float(p[0])) > 0.75 or not (-0.50 <= float(p[1]) <= 1.95):
            # Puck is off the rink. Chasing it produced targets like
            # [-0.43, -3.97, 0.83], 14 failed IK calls and a match-ending
            # 'no reachable pre-stroke pose'. Nothing to aim at: report and let
            # the rally decide.
            self.aborts += 1
            return "abort"
        if recover:
            v = np.zeros(3)
        elif sign * float(v[1]) > -0.05:
            return False

        if BLOCK_V > 0 and not recover and float(np.linalg.norm(v[:2])) >= BLOCK_V:
            res = self.block(tag, p, v, sign, hit_y, goal_y)
            if res is not None:
                return res

        # Lateral aim spread keeps the rally from being a metronome down the
        # centre line, and gives the bank solver something to work with.
        gx = 0.0 if recover else float(np.clip(task.rng.uniform(-AIM_SPREAD, AIM_SPREAD),
                                               -GOAL_MOUTH + .02, GOAL_MOUTH - .02))

        geo = self.geometry(p, v, sign, hit_y, goal_y, recover, mode, gx)
        if geo is None:
            if recover:
                raise RuntimeError("%s: no reachable aim for a stationary puck" % tag)
            res = self.block(tag, p, v, sign, hit_y, goal_y)
            if res is not None:
                return res
            # Puck is drifting laterally or has already passed the strike line:
            # there is no sensible stroke. Let the rally play out instead of
            # aborting the match.
            self.aborts += 1
            return "abort"
        intercept, desired, normal, angle, mode, yq = geo

        radius = task.MALLET_RADIUS * INRADIUS + task.PUCK_RADIUS
        ee_q = robot.right_ee.child_link.entity.pose.q
        q_now = np.asarray(robot.get_right_arm_jointState()[:6], float)
        offset = np.asarray(robot.get_right_ee_pose()[:3]) - mallet.pose.p
        d0 = self.facet_delta(angle, mallet.pose.q)

        # pre-stroke pose: longest collision-free straight stroke.
        # A dead puck is poked with a short stroke: every centimetre of backswing
        # costs reach, and the arm's usable band is only ~0.3 m deep.
        task.phase = '%s_positioning' % tag
        lengths = (np.arange(0.14, 0.049, -0.02) if recover
                   else np.arange(task.stroke_length, .099, -.02))
        if recover:
            # A stationary puck can sit on the straight path from the arm to its
            # pre-stroke pose, so the positioning move would sweep it away before
            # the stroke starts (measured: puck leaves at 2.5 m/s during approach).
            # Only when the puck is not clearly ahead of the mallet, dodge sideways.
            quat0 = self.apply_delta(d0, ee_q)
            m_now = np.asarray(mallet.pose.p, float)
            ahead = sign * (float(intercept[1]) - float(m_now[1]))
            if ahead < 0.10:
                off0 = np.asarray(robot.get_right_ee_pose()[:3]) - m_now
                lat = 0.22 * (1.0 if m_now[0] >= intercept[0] else -1.0)
                try:
                    pp = task._plan(tag, np.array([intercept[0] + lat, m_now[1], intercept[2]]) + off0, quat0)
                    task._execute(tag, task._resample(tag, pp, 6))
                except RuntimeError:
                    pass
        best, last_err = None, None
        for d in (d0, wrap(d0 + math.pi)):
            quat = self.apply_delta(d, ee_q)
            for length in lengths:
                start = intercept - (radius + length / 2) * normal
                # Wind-up behind a puck hugging the board ends up outside it. The
                # only IK branch reaching there lifts the whole arm off the table.
                if abs(float(start[0])) > WALL_X - 0.06:
                    continue
                try:
                    # A dead puck has no deadline: pay for RRT rather than give
                    # up from a pose the previous block left the arm in.
                    path = task._plan(tag, start + offset, quat, fallback=bool(recover))
                except RuntimeError as exc:
                    last_err = exc
                    continue
                roll = self.roll_excursion(q_now, path)
                if best is None or roll < best[0]:
                    best = (roll, d, quat, length, path, False)
                break
        if best is None and not recover:
            # No wind-up fits and the puck is still moving. A push cannot catch
            # it: PUSH_SPEED caps the mallet at 0.40 m/s while the puck leaves at
            # 0.9-1.5, so the mallet arrives ~10 cm short and the stroke whiffs.
            # Park on the line instead: the puck comes to the mallet.
            res = self.block(tag, p, v, sign, hit_y, goal_y)
            if res is not None:
                return res
            self.aborts += 1
            return "abort"
        if best is None and recover:
            # A dead puck has no deadline, so pay for an RRT plan instead of
            # giving up: the screw planner fails outright from a pose the arm was
            # left in by the previous block (observed: 'no reachable pre-stroke
            # pose' ends the match right after a block).
            for d in (d0, wrap(d0 + math.pi)):
                quat = self.apply_delta(d, ee_q)
                length = lengths[0]
                start = intercept - (radius + length / 2) * normal
                if abs(float(start[0])) > WALL_X - 0.06:
                    continue
                try:
                    path = task._plan(tag, start + offset, quat, fallback=True)
                except RuntimeError as exc:
                    last_err = exc
                    continue
                best = (self.roll_excursion(q_now, path), d, quat, length, path, False)
                print('%s: recover via RRT' % tag, flush=True)
                break
        if best is None:
            # No room for a wind-up: the puck sits too close to the board. Do not
            # give up -- start the mallet right behind the puck and push it. A
            # push needs PUSH_GAP of clearance, not a full backswing.
            cand = intercept - (radius + PUSH_GAP) * normal
            # A puck resting against the board puts the push start a centimetre
            # outside the tolerance and the whole match used to end there
            # ('no reachable pre-stroke pose (None)' with no planning attempted).
            # Clamp the start back inside the board instead of giving up.
            edge = WALL_X - PUSH_EDGE
            clamped = float(np.clip(cand[0], -edge, edge))
            if abs(clamped - float(cand[0])) <= 0.05:
                cand[0] = clamped
            if abs(float(cand[0])) <= edge:
                for d in (d0, wrap(d0 + math.pi)):
                    quat = self.apply_delta(d, ee_q)
                    try:
                        path = task._plan(tag, cand + offset, quat, fallback=bool(recover))
                    except RuntimeError as exc:
                        last_err = exc
                        continue
                    best = (self.roll_excursion(q_now, path), d, quat,
                            2 * PUSH_GAP + PUSH_THROUGH, path, True)
                    break
        if best is None:
            raise RuntimeError("%s: no reachable pre-stroke pose (%s)" % (tag, last_err))
        roll0, delta, quat, length, positioning, push = best

        # ---- "too fast to swing at" -------------------------------------------
        # Decided on time, not on a speed threshold: whatever the incoming speed,
        # what matters is whether positioning + wrist settle + strike fits before
        # the puck reaches the strike line. When it does not, the arm is still
        # travelling at the instant contact should happen, so the stroke is spent
        # for nothing -- park the mallet on the line instead and let the puck come
        # to it. The measurement below uses the fresh puck state because planning
        # already burned a few tenths of a second.
        if BLOCK_AUTO and not recover and not push and not task.winner:
            p_now = task.puck.pose.p
            v_now = task.puck_physics.linear_velocity
            if abs(float(v_now[1])) > 1e-3:
                t_arr = (hit_y - float(p_now[1])) / float(v_now[1])
                t_need = len(positioning["position"]) * dt + SETTLE_T + STRIKE_TIME
                if t_arr - t_need < BLOCK_SLACK:
                    res = self.block(tag, np.asarray(p_now, float).copy(),
                                     np.asarray(v_now, float).copy(),
                                     sign, hit_y, goal_y)
                    if res is not None:
                        print("%s: swing needs %.2f s, puck in %.2f s -> BLOCK"
                              % (tag, t_need, t_arr), flush=True)
                        return res
        if push:
            print("%s: push stroke -- no wind-up fits (start x=%.3f)" % (tag, float(cand[0])))
        task._execute(tag, task._resample(tag, positioning, 99))

        # Stage 1: let the wrist settle -- the facet is re-measured afterwards.
        q_hold = np.asarray(robot.get_right_arm_jointState()[:6], float)
        n_min = int(round(SETTLE_T / dt))
        n_max = int(round(SETTLE_MAX / dt))
        prev_yaw, still = body_yaw(mallet.pose.q), 0
        for i in range(n_max):
            task._command(tag, q_hold, np.zeros(6))
            task._step()
            if task.winner:
                break
            y = body_yaw(mallet.pose.q)
            still = still + 1 if abs(y - prev_yaw) < 0.0015 else 0
            prev_yaw = y
            if still >= 30 and i >= n_min:
                break

        # Stage 2: re-measure puck and wrist, then re-plan.
        p2 = task.puck.pose.p.copy()
        v2 = np.zeros(3) if recover else task.puck_physics.linear_velocity.copy()
        md = mode
        if not recover and abs(float(v2[1])) > 0.05:
            # a puck that clipped a board arrives with lateral velocity; planning
            # the stale straight-line intercept then lands a glancing blow
            arr2 = (hit_y - p2[1]) / v2[1]
            if 0.02 < arr2 < 1.2:
                ip2 = p2 + v2 * arr2
                skew = abs(float(ip2[0] - intercept[0])) + abs(float(v2[0])) * 0.35
                if skew >= 0.05 and md != "bank":
                    md = "safe"
        geo2 = self.geometry(p2, v2, sign, hit_y, goal_y, recover, md, gx) \
            or self.geometry(p2, v2, sign, hit_y, goal_y, recover, "aim", gx)
        if geo2 is None:
            # The puck has already passed the strike line, so there is nothing to
            # hit. Do not swing: report an abort and let the rally decide.
            self.aborts += 1
            return "abort"
        intercept2, desired2, normal2, angle2, mode2, yq2 = geo2

        # A poke is not a shot: the stage-1 attitude is already aligned and a
        # second correction cannot be tracked inside a 0.14 m stroke.
        d1 = 0.0 if recover else self.facet_delta(angle2, mallet.pose.q)
        q_cur = np.asarray(robot.get_right_arm_jointState()[:6], float)
        offset = np.asarray(robot.get_right_ee_pose()[:3]) - mallet.pose.p
        ee_q2 = robot.right_ee.child_link.entity.pose.q
        strike, last_err = None, None
        for d in (d1, wrap(d1 + math.pi)):
            quat2 = self.apply_delta(d, ee_q2)
            if push:
                # Drive the mallet through the puck instead of stopping at it.
                target = intercept2 + PUSH_THROUGH * normal2 + offset
            else:
                target = intercept2 + (length / 2 - radius) * normal2 + offset
            try:
                # Deliberately NO RRT fallback here: the strike segment needs a
                # tame pose, and the RRT solutions wind the wrist up to 3.1 rad
                # (a visible flip) for +2 returns. Fail loudly instead.
                path = task._plan(tag, target, quat2)
            except RuntimeError as exc:
                last_err = exc
                continue
            roll = self.roll_excursion(q_cur, path)
            if strike is None or roll < strike[0]:
                strike = (roll, d, quat2, path)
        if strike is None:
            raise RuntimeError("%s: no reachable strike pose (%s)" % (tag, last_err))
        roll1, delta2, quat2, path = strike

        v = task.puck_physics.linear_velocity.copy()
        required = max(.40, float(np.dot(v, normal2) + np.dot(desired2 - v, normal2) / KAPPA))
        required = min(required, MAX_STROKE_SPEED)
        if push:
            # The position servo lags ~10 cm at stroke speed, which is more than
            # the whole push: a stationary puck has to be reached, it does not
            # come to the mallet. Run the push slow so the arm tracks it.
            required = min(required, PUSH_SPEED)
            path = ramp_path(path, dt, PUSH_RAMP)
        points = task._points(tag, path)
        speeds = np.gradient(points @ normal2, dt)
        path = task._resample(tag, path, np.clip(required / max(float(np.max(speeds)), .01), .25, 9))
        points = task._points(tag, path)
        speeds = np.gradient(points @ normal2, dt)
        # Timing anchor: the instant the mallet centre is closest to the contact
        # point. Using the peak of the normal speed instead (as the official code
        # does) is only right when the stroke runs along +y; for a 30 deg bank
        # stroke the peak lands early and the puck hits the mallet's side.
        contact_pt = np.asarray(intercept2, float) - radius * normal2
        i_contact = int(np.argmin(np.linalg.norm(points[:, :2] - contact_pt[:2], axis=1)))
        t_contact = i_contact * dt
        if os.environ.get("DBG"):
            print("DBG %s push=%d i_contact=%d n=%d t_contact=%.3f" % (tag, push, i_contact, len(path["position"]), t_contact))
        target_y = float(intercept2[1])
        task.predictions.append({'player': tag, 'intercept': intercept2.tolist(),
                                 'peak_time': t_contact,
                                 'planned_peak_mallet_speed': float(np.max(speeds)),
                                 'target_return_speed': task.return_speed,
                                 'stroke_length_m': float(length), 'mode': mode2})

        nwall, prev_vx, scale = 0, None, 1.0
        if not recover:
            task.phase = '%s_tracking' % tag
            exit_reason = "timeout"
            for _ in range(1800):
                pp, vv = task.puck.pose.p, task.puck_physics.linear_velocity
                if prev_vx is not None and abs(float(vv[0]) - prev_vx) > .12:
                    nwall += 1
                prev_vx = float(vv[0])
                if sign * vv[1] >= -.02 or task.winner:
                    exit_reason = "no_incoming"
                    break
                T = (target_y - pp[1]) / vv[1]
                if T <= t_contact + dt:
                    exit_reason = "on_time"
                    # Land the contact exactly at T: the path is open loop, so a
                    # few ms of trigger quantisation is a few degrees of contact
                    # normal for an angled (bank) stroke.
                    if T > 0.03 and t_contact > 0.03:
                        sc = T / t_contact
                        if 0.70 < sc < 1.45:
                            path = retime_path(path, sc)
                            scale = sc
                    break
                task._step()
        else:
            exit_reason = "recover"

        task.phase = '%s_striking' % tag
        p_strike = task.puck.pose.p.copy()
        n_hits_before = len(task.hits)
        self.stats.append({'tag': tag, 'mode': mode2, 'recover': bool(recover),
                           'facet_delta_plan': round(math.degrees(d0), 2),
                           'facet_delta_final': round(math.degrees(delta2), 2),
                           'roll_plan': round(float(roll0), 3), 'roll_strike': round(float(roll1), 3),
                           'length': round(float(length), 3), 'required': round(required, 3),
                           'push': bool(push),
                           'bank_yq': None if yq2 is None else round(float(yq2), 3)})
        task._execute(tag, path, release_on_hit=not push)
        self.shot += 1
        hit = task.hits[-1] if len(task.hits) > n_hits_before else None
        self.last = {'tag': tag, 'mode': mode2, 'recover': bool(recover), 'hit': hit is not None}

        if TRACE:
            mq = np.asarray(mallet.pose.q, float)
            e_yaw = float(t3d.euler.quat2euler(mq)[2])
            k_e = round((angle2 - e_yaw) / FACE_STEP - .5)
            d_euler = math.degrees(wrap(angle2 - (e_yaw + (k_e + .5) * FACE_STEP)))
            self.traces.append({
                'tag': tag, 'mode': mode2, 'exit': exit_reason,
                'p_strike': [round(float(x), 3) for x in p_strike[:2]],
                'delta_body': round(math.degrees(d0), 2), 'delta_euler': round(d_euler, 1),
                'roll0': round(float(roll0), 2), 'roll1': round(float(roll1), 2),
                'bank_yq': None if yq2 is None else round(float(yq2), 3),
                'wall_bumps': nwall,
                'new_hit': hit is not None,
                'v_after': [round(float(x), 3) for x in task.puck_physics.linear_velocity[:2]],
                'impulse': round(float(hit['impulse_Ns']), 4) if hit else None,
                'lat_mm': round(1000 * float(hit['position'][0] - task.mallets[tag].pose.p[0]), 1) if hit else None,
            })
        return True


def build_duel(seed):
    with open(os.path.join(PKG, "task_config", "air_hockey_duel.yml"), "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["task_name"] = "air_hockey_duel"
    args["task_config"] = "air_hockey_duel"
    with open(os.path.join(PKG, "task_config", "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        registry = yaml.load(f.read(), Loader=yaml.FullLoader)

    def load_cfg(p):
        return yaml.load(open(p, "r", encoding="utf-8").read(), Loader=yaml.FullLoader)

    emb = args["embodiment"]
    args["left_robot_file"] = registry[emb[0]]["file_path"]
    args["right_robot_file"] = registry[emb[0]]["file_path"]
    args["dual_arm_embodied"] = True
    args["left_embodiment_config"] = load_cfg(os.path.join(PKG, args["left_robot_file"], "config.yml"))
    args["right_embodiment_config"] = load_cfg(os.path.join(PKG, args["right_robot_file"], "config.yml"))
    args["save_data"] = False
    args["render_freq"] = 0
    args["need_plan"] = True
    args["max_returns"] = MAX_RETURNS
    from envs import air_hockey_duel as tm
    task = tm.air_hockey_duel()
    task.setup_demo(now_ep_num=0, seed=seed, **args)
    task._execute = wrap_execute(task)
    return task


def run_rally(task, ctrl, max_returns=40):
    """Serve, then keep playing: whiffs and stalled pucks no longer end the match."""
    task.launched = True
    task.phase = 'serve'
    task.puck_physics.set_linear_velocity(task.incoming['velocity'])
    task.puck_physics.set_angular_velocity([0, 0, task.incoming['spin_rad_s']])
    task.velocity_initializations += 1

    failure, whiffs, recoveries, reverts, aborts, guard = None, 0, 0, 0, 0, 0
    rec_miss = 0
    resets = 0
    waits = 0
    clears = 0
    rally_t0 = time.time()
    home = np.asarray(task.puck.pose.p, float).copy()
    home_q = np.asarray(task.puck.pose.q, float).copy()
    try:
        while (len(task.hits) < max_returns and guard < 6 * max_returns
               and time.time() - rally_t0 < MAX_RALLY_S):
            guard += 1
            if task.winner:
                break
            p = task.puck.pose.p.copy()
            v = task.puck_physics.linear_velocity.copy()
            if not np.all(np.isfinite(v)):
                failure = 'non_finite_puck'
                break

            speed_xy = float(np.linalg.norm(v[:2]))
            if speed_xy < STALL or (abs(float(v[1])) < STALL_ANG and speed_xy < STALL_TOTAL):
                # dead puck: whoever owns this half pokes it back
                reach_right = float(p[1]) <= RIGHT_REACH
                reach_left = float(p[1]) >= LEFT_REACH
                if not (reach_right or reach_left):
                    # Died between the two reachable bands: no arm can touch
                    # it. In a real rally this is a dead puck and play is
                    # restarted from a serve, so do that instead of ending.
                    resets += 1
                    if resets > MAX_RESET:
                        failure = 'deadzone_unreachable'
                        break
                    pose = sapien.Pose(home, home_q)
                    try:
                        task.puck_physics.set_pose(pose)
                    except Exception:
                        task.puck_physics.pose = pose
                    task.puck_physics.set_linear_velocity(task.incoming['velocity'])
                    task.puck_physics.set_angular_velocity([0, 0, task.incoming['spin_rad_s']])
                    task.velocity_initializations += 1
                    for _ in range(3):
                        task._step()
                    print('RESET %d dead puck y=%.2f -> serve' % (resets, float(p[1])), flush=True)
                    continue
                if recoveries >= MAX_RECOVER:
                    failure = 'stalled_unreachable'
                    break
                who = 'right' if p[1] < MID_Y else 'left'
                before = len(task.hits)
                ok, moved = False, False
                for md in ('aim', 'safe', 'recover_safe'):
                    # A failed poke can knock the puck into the other half; the
                    # retry then asks the wrong arm to poke a puck 0.9 m behind
                    # it and the plan dies on an unreachable target. Re-decide.
                    p_now = task.puck.pose.p
                    if (who == 'right') != (float(p_now[1]) < MID_Y):
                        moved = True
                        break
                    try:
                        ctrl(who, recover=True, mode=md)
                        ok = True
                        break
                    except RuntimeError as exc:
                        failure = 'recover: %s' % exc
                if moved:
                    failure = None
                    continue
                if not ok:
                    break
                if len(task.hits) == before:
                    # A poke can slip past a puck resting on the board; give the
                    # arm a couple more looks before calling the puck dead.
                    rec_miss += 1
                    if rec_miss >= MAX_REC_MISS:
                        failure = 'recover_no_contact'
                        break
                    continue
                recoveries += 1
                whiffs = 0
                rec_miss = 0
                print('RECOVER %d %s y=%.2f -> %d returns'
                      % (recoveries, who, p[1], len(task.hits)), flush=True)
                continue

            near_hit = -.075 - (task.stroke_length - .10) / 2
            action, tag, hit_y_tag = decide(p, v, near_hit)
            if action is None:
                # A board is in the way, or the puck is still inside our band on
                # its way out.  Do not swing: park and re-decide when a clean leg
                # exists.  Swinging here is what produced intercepts outside the
                # rink and strokes aimed at where the puck never goes.
                waits += 1
                if waits == 1 and float(p[1]) <= RIGHT_REACH + 0.04:
                    # the puck is inside our band on its way out: step out of
                    # its path so it can leave instead of being trapped
                    try:
                        ctrl._home("right")
                    except Exception:
                        pass
                parked = 0
                budget = int(WAIT_MAX_S / task.scene.get_timestep())
                while parked < budget:
                    parked += 1
                    task._step()
                    if task.winner:
                        break
                    p2 = task.puck.pose.p
                    v2 = task.puck_physics.linear_velocity
                    if float(np.linalg.norm(v2[:2])) < STALL:
                        break
                    if decide(p2, v2, near_hit)[0] is not None:
                        break
                if task.winner:
                    break
                continue
            poke = False
            before = len(task.hits)
            try:
                res = ctrl(tag, recover=poke)
            except RuntimeError as exc:
                failure = str(exc)
                print('Controller:', failure, flush=True)
                break
            if res == "abort":
                # the puck had already passed the strike line: nothing to hit.
                # Let it play out (goal / rebound / stall) before deciding again.
                aborts += 1
                if aborts > MAX_ABORT:
                    failure = 'puck_passed'
                    break
                vy0 = float(v[1])
                for _ in range(400):
                    task._step()
                    if task.winner:
                        break
                    vv = task.puck_physics.linear_velocity
                    if float(vv[1]) * vy0 < 0 or float(np.linalg.norm(vv[:2])) < STALL:
                        break
                continue
            if len(task.hits) > before:
                aborts = 0
            if len(task.hits) == before:
                whiffs += 1
                if whiffs >= MAX_WHIFF:
                    v_now = task.puck_physics.linear_velocity
                    if float(np.linalg.norm(v_now[:2])) < 0.30 and resets < MAX_RESET:
                        # Mis-hit: the puck is crawling next to the striker and
                        # the same stroke keeps missing it. Restart the rally the
                        # way a referee would.
                        resets += 1
                        pose = sapien.Pose(home, home_q)
                        try:
                            task.puck_physics.set_pose(pose)
                        except Exception:
                            task.puck_physics.pose = pose
                        task.puck_physics.set_linear_velocity(task.incoming['velocity'])
                        task.puck_physics.set_angular_velocity([0, 0, task.incoming['spin_rad_s']])
                        task.velocity_initializations += 1
                        for _ in range(3):
                            task._step()
                        print('RESET %d whiff on slow puck y=%.2f -> serve'
                              % (resets, float(task.puck.pose.p[1])), flush=True)
                        whiffs = 0
                        continue
                    failure = 'missed_return'
                    break
                continue
            whiffs = 0
            expected = 1 if tag == 'right' else -1
            if expected * task.puck_physics.linear_velocity[1] <= .02:
                reverts += 1
                if reverts > MAX_WHIFF + 1:
                    failure = 'non_reversing_contact'
                    break
            else:
                reverts = 0
    except RuntimeError as exc:
        failure = str(exc)
        print('Controller:', failure, flush=True)

    if failure:
        for _ in range(1200):
            task._step()
            if task.winner or np.linalg.norm(task.puck_physics.linear_velocity[:2]) < .02:
                break
    task.phase = 'goal' if task.winner else ('rally_limit' if not failure else 'stopped')
    for _ in range(60):
        task._step()
    task.info['duel'] = {'returns': len(task.hits), 'hits': task.hits, 'winner': task.winner,
                         'end_reason': task.phase, 'controller_failure': failure,
                         'recoveries': recoveries, 'whiffs': whiffs, 'resets': resets,
                         'board_waits': waits, 'clears': clears,
                         'velocity_initializations': task.velocity_initializations,
                         'predictions': task.predictions,
                         'target_return_speed_m_s': task.return_speed,
                         'stroke_length_m': task.stroke_length}
    return task.info


def main():
    summary = []
    for m in range(N_MATCH):
        seed = SEED0 + m
        task = build_duel(seed)
        ctrl = Controller(task)
        writer = real_scene = None
        if RECORD:
            import imageio.v2 as imageio
            os.makedirs(VID_DIR, exist_ok=True)
            cam = add_camera(task)
            writer = imageio.get_writer(os.path.join(VID_DIR, "duel_%s_seed%d.mp4" % (TAG, seed)),
                                        fps=VID_FPS, codec="libx264", macro_block_size=1)
            real_scene = task.scene
            task.scene = Recorder(real_scene, cam, writer, VID_EVERY)

        try:
            run_rally(task, ctrl, MAX_RETURNS)
        except RuntimeError as exc:
            print("match %d: %s" % (m, exc), flush=True)
        finally:
            if writer is not None:
                task.scene = real_scene
                writer.close()

        info = task.info.get("duel", {})
        n_bank = sum(1 for s in ctrl.stats if s["mode"] == "bank")
        n_blk = sum(1 for s in ctrl.stats if s["mode"] == "block")
        n_rec = sum(1 for s in ctrl.stats if s["recover"])
        max_roll = max([s["roll_plan"] for s in ctrl.stats] or [0.0])
        row = {"match": m, "seed": seed, "returns": info.get("returns", len(task.hits)),
               "winner": info.get("winner"), "end_reason": info.get("end_reason"),
               "controller_failure": info.get("controller_failure"),
               "recoveries": info.get("recoveries"), "whiffs": info.get("whiffs"),
               "resets": info.get("resets", 0),
               "bank_shots": n_bank, "block_strokes": n_blk, "recover_strokes": n_rec,
               "max_roll_rad": round(max_roll, 3), "last": ctrl.last,
               "hits": [(h["player"], round(float(h["puck_velocity_after"][1]), 2)) for h in task.hits],
               "stats": ctrl.stats, "traces": ctrl.traces}
        summary.append(row)
        print("match %d seed %d: returns=%s winner=%s end=%s fail=%s bank=%d blk=%d rec=%d reset=%d roll=%.2f"
              % (m, seed, row["returns"], row["winner"], row["end_reason"],
                 row["controller_failure"], n_bank, n_blk, n_rec, row["resets"], max_roll), flush=True)
        if TRACE:
            for k, t in enumerate(ctrl.traces):
                print("  S%02d %-5s %-6s d_body=%6.2f d_euler=%7.1f roll=%.2f bumps=%d lat=%s v_after=%s"
                      % (k + 1, t['tag'], t['mode'], t['delta_body'], t['delta_euler'],
                         t['roll0'], t['wall_bumps'], t['lat_mm'], t['v_after']), flush=True)
        try:
            task.close_env()
        except Exception:
            pass

    n_ret = [r["returns"] for r in summary]
    print("---- DUEL %s ----" % TAG)
    print("matches %d | returns %s | avg %.2f | max %d | right scored %d | bank %d | rec %d | max_roll %.2f"
          % (len(summary), n_ret, float(np.mean(n_ret)) if n_ret else 0.0, max(n_ret or [0]),
             sum(1 for r in summary if r["winner"] == "right"),
             sum(r["bank_shots"] for r in summary), sum(r["recover_strokes"] for r in summary),
             max([r["max_roll_rad"] for r in summary] or [0])))
    json.dump(summary, open(OUT + "/duel_%s.json" % TAG, "w"), indent=1)
    print("DUEL_DONE", flush=True)


if __name__ == "__main__":
    main()
