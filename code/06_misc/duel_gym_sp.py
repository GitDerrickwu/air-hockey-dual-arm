"""Self-play duel gym: both arms are driven by policies at 25 Hz.

Each arm is controlled like the right arm in duel_gym, in one of two modes:
  obs_mode "with_ref" + action_mode "residual"  the policy adds a small residual to the
      analytic base controller's reference (duel_gym's original scheme);
  obs_mode "kin" + action_mode "absolute"        the policy sees the physical state only and
      gives the mallet target itself, as a point of the arm's reachable fan (abs_ctl.py).
Then CLIK (mplib) -> velocity-limited joint path -> task._command, 10 substeps per action.  The left arm is the right arm rotated 180 degrees about the
table centre (bases at (0.30, -0.78) and (-0.30, 1.78)), so it sees the same situation in its
own frame, x' = -x, y' = 1 - y, and one network can drive both arms.

No scripted controller takes part.  An episode runs from the serve until a goal, until one
side fails to return the puck, until the puck stalls, or until the action cap.  Each arm
keeps its own transition stream with its own reward (+3 per own hit, a quality bonus, +10
for a goal scored, -5 for a goal conceded, -3 when it is the side that failed to return,
-0.01 per action).
"""
import math
import os
import sys

import numpy as np

from abs_ctl import KIN_DIM, kin_obs, to_target  # noqa: E402
from duel_gym import (ACT_DIM, BASE_P, CTRL_DT, EMA_ALPHA, MALLET_FROM_EE, MALLET_Z, M_X, M_Y, N_SUB,
                      PKG, RES_LIM_XY, RES_LIM_XY_STRIKE, RES_LIM_YAW, ROOT, STRIKE_SPEED_REF, VEL_LIM,
                      _load_args, _official_success, norm_obs, obs_dim)

TAGS = ("right", "left")


def stack(rows, dim, done=False):
    if not rows:
        z = np.zeros((0, dim), dtype=np.float32)
        return dict(obs=z, act=np.zeros((0, ACT_DIM), dtype=np.float32), rew=np.zeros(0, dtype=np.float32),
                    next=z, done=np.zeros(0, dtype=np.float32))
    obs = np.stack([r[0] for r in rows]).astype(np.float32)
    act = np.stack([r[1] for r in rows]).astype(np.float32)
    rew = np.asarray([r[2] for r in rows], dtype=np.float32)
    nxt = np.stack([r[3] for r in rows]).astype(np.float32)
    d = np.zeros(len(obs), dtype=np.float32)
    if done:
        d[-1] = 1.0
    return dict(obs=obs, act=act, rew=rew, next=nxt, done=d)


class Arm:
    """One arm's controller.  Everything is expressed in the arm's own frame."""

    def __init__(self, gym, tag):
        import sapien
        self.gym, self.tag = gym, tag
        self.left = tag == "left"
        task = gym.task
        self.player = task.robot.players[tag]
        planner = self.player.right_planner.planner
        self.pm = planner.pinocchio_model
        self.link_id = planner.move_group_link_id
        self.idx = list(planner.move_group_joint_indices)
        self.base_q = self.player.right_entity.get_qpos().copy()
        lim = np.asarray(self.pm.get_joint_limits(), dtype=np.float64)
        if lim.shape == (len(self.base_q), 1, 2):
            self.q_min, self.q_max = lim[:, 0, 0], lim[:, 0, 1]
        elif lim.shape == (2, len(self.base_q)):
            self.q_min, self.q_max = lim[0], lim[1]
        else:
            self.q_min = np.full(len(self.base_q), -3.14)
            self.q_max = np.full(len(self.base_q), 3.14)
        self.tool_quat = np.asarray(task.embodiment_config["tool_quat"], dtype=np.float64)
        self.mallet = task.mallets[tag]
        self.body = self.mallet.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        self.base = gym.base_cls()
        self.q_prev = np.asarray(self.player.get_right_arm_jointState()[:6], dtype=np.float64)
        self.a_f = np.zeros(3)
        self.ref = (self.base.ready.copy(), 0.0, "WAIT")
        m = self.mallet.pose.p
        self.tgt = np.asarray(self.f(float(m[0]), float(m[1])), dtype=np.float64)   # slew limiter state
        self.tgt_yaw = 0.0
        self.rows = np.zeros((N_SUB, 6))
        self.vel = np.zeros((N_SUB, 6))
        self.cur, self.cur_r = None, 0.0

    def f(self, x, y):
        """World x, y in this arm's frame; the left arm's table is rotated by 180 degrees."""
        return (-x, 1.0 - y) if self.left else (x, y)

    def fv(self, vx, vy):
        """World planar velocity in this arm's frame (a rotation moves no origin)."""
        return (-vx, -vy) if self.left else (vx, vy)

    def puck(self):
        task = self.gym.task
        return (self.f(float(task.puck.pose.p[0]), float(task.puck.pose.p[1]))
                + self.fv(float(task.puck_physics.linear_velocity[0]), float(task.puck_physics.linear_velocity[1])))

    def yaw(self):
        import transforms3d as t3d
        q_ee = np.asarray(self.player.get_right_ee_pose()[3:7], dtype=np.float64)
        if self.left:
            q_ee = t3d.quaternions.qmult([0.0, 0.0, 1.0, 0.0], q_ee)
        q_rel = t3d.quaternions.qmult(q_ee, t3d.quaternions.qconjugate(self.tool_quat))
        return float(t3d.euler.quat2euler(q_rel)[2])

    def obs(self):
        task = self.gym.task
        w = task.puck_physics.angular_velocity
        m, mv = self.mallet.pose.p, self.body.linear_velocity
        px, py, vx, vy = self.puck()
        mx, my = self.f(float(m[0]), float(m[1]))
        ux, uy = self.fv(float(mv[0]), float(mv[1]))
        if self.gym.obs_mode == "kin":     # the network alone: no analytic reference is involved
            return kin_obs(px, py, vx, vy, float(w[2]) if len(w) > 2 else 0.0, mx, my, ux, uy, self.yaw())
        ref_xy, _, phase = self.ref
        raw = norm_obs([px, py, vx, vy, float(w[2]) if len(w) > 2 else 0.0,
                        mx, my, ux, uy, self.yaw(),
                        float(ref_xy[0]), float(ref_xy[1]), 1.0 if phase == "STRIKE" else 0.0])
        return raw if self.gym.obs_mode == "with_ref" else raw[:10]

    def clik(self, mallet_xy, yaw):
        """Closed-loop IK for the full EE pose, in the arm's base frame.  Accepts only position
        < 2 mm, orientation < 0.1 rad and joint continuity < clik_cont rad; else None."""
        import mplib
        import transforms3d as t3d
        stat = self.gym.ik_stat
        ee_base = np.array([mallet_xy[0] - MALLET_FROM_EE[0], mallet_xy[1] - MALLET_FROM_EE[1],
                            MALLET_Z - MALLET_FROM_EE[2]]) - BASE_P
        quat = t3d.quaternions.qmult(t3d.euler.euler2quat(0, 0, yaw), self.tool_quat)
        pose_obj = mplib.Pose(p=ee_base.tolist(), q=list(map(float, quat)))
        q_init = self.base_q.copy()
        q_init[self.idx] = self.q_prev
        try:
            out = self.pm.compute_IK_CLIK_JL(self.link_id, pose_obj, q_init.astype(np.float64),
                                             self.q_min.astype(np.float64), self.q_max.astype(np.float64),
                                             eps=1e-4, max_iter=100, dt=0.1, damp=1e-8)
        except Exception:
            stat["exception"] += 1
            return None
        q_full = np.asarray(out[0], dtype=np.float64).ravel()
        ok = bool(out[1]) if len(out) > 1 else True
        if len(q_full) != len(self.base_q) or not ok:
            stat["solver"] += 1
            return None
        self.base_q[self.idx] = q_full[self.idx]
        self.pm.compute_forward_kinematics(self.base_q)
        pose = self.pm.get_link_pose(self.link_id)
        if np.linalg.norm(np.asarray(pose.p) - ee_base) > 2e-3:
            stat["position"] += 1
            return None
        if self.gym.clik_strict:
            q_fk = np.asarray([pose.q[3], pose.q[0], pose.q[1], pose.q[2]])
            q_cmd = np.asarray([quat[3], quat[0], quat[1], quat[2]])
            dot = abs(float(np.dot(q_fk / np.linalg.norm(q_fk), q_cmd / np.linalg.norm(q_cmd))))
            if 2 * np.arccos(min(dot, 1.0)) > 0.1:
                stat["orientation"] += 1
                return None
            if np.linalg.norm(q_full[self.idx] - self.q_prev) > self.gym.clik_cont:
                stat["continuity"] += 1
                return None
        stat["ok"] += 1
        return q_full[self.idx]

    def target(self, a, ref_xy, ref_yaw, phase):
        if self.gym.action_mode == "residual":
            r_lim = RES_LIM_XY_STRIKE if phase == "STRIKE" else RES_LIM_XY
            res = a * np.array([r_lim, r_lim, RES_LIM_YAW])
            xy = np.array([ref_xy[0], ref_xy[1]]) + res[:2]
            yaw = float(ref_yaw + res[2])
        else:   # absolute: a point of the reachable fan, see abs_ctl.to_target
            x, y, yaw = to_target(a)
            xy = np.array([x, y])
        return xy, float(np.clip(yaw, -np.pi, np.pi))

    def slew(self, xy, yaw):
        """Limits how far the mallet target may move in one action (0 = off)."""
        gym = self.gym
        if gym.slew <= 0 or self.tgt is None:
            self.tgt, self.tgt_yaw = np.asarray(xy, dtype=np.float64), float(yaw)
            return xy, yaw
        d = np.asarray(xy, dtype=np.float64) - self.tgt
        n = float(np.linalg.norm(d))
        if n > gym.slew:
            d *= gym.slew / n
        self.tgt = self.tgt + d
        self.tgt_yaw += float(np.clip(yaw - self.tgt_yaw, -gym.slew_yaw, gym.slew_yaw))
        return self.tgt.copy(), self.tgt_yaw

    def act(self, policy):
        """One action: reference, observation, policy, IK and the next 10-substep joint path."""
        task = self.gym.task
        gym = self.gym
        if gym.obs_mode == "kin":
            ref_xy, ref_yaw, phase = self.base.ready, 0.0, "KIN"
        else:
            px, py, vx, vy = self.puck()
            recover = bool(task.shot_contact and vy > 0.02)
            ref_xy, ref_yaw, phase, _ = self.base.ref([px, py], [vx, vy], recover=recover)
            self.ref = (ref_xy, ref_yaw, phase)
        o = self.obs()
        a = np.clip(np.asarray(policy(o), dtype=np.float64).ravel(), -1.0, 1.0)
        if gym.record:
            if self.cur is not None:
                r = self.cur_r - 0.01 - 0.01 * float(np.abs(a - self.cur[1]).sum())
                gym.buf[self.tag].append((self.cur[0], self.cur[1], r, o))
            self.cur_r = 0.0
            self.cur = (o, a.copy())
        self.a_f = gym.ema_alpha * a + (1 - gym.ema_alpha) * self.a_f
        xy, yaw = self.target(self.a_f, ref_xy, ref_yaw, phase)
        xy, yaw = self.slew(xy, yaw)
        q_t = self.clik(xy, yaw)
        if q_t is None:
            q_t = self.q_prev
        q_cur = np.asarray(self.player.get_right_arm_jointState()[:6], dtype=np.float64)
        dq = np.clip(q_t - q_cur, -VEL_LIM * 0.98 * CTRL_DT, VEL_LIM * 0.98 * CTRL_DT)
        self.rows = np.stack([q_cur + dq * (i / (N_SUB - 1)) for i in range(N_SUB)])
        self.vel = np.repeat((dq / CTRL_DT)[None, :], N_SUB, axis=0)
        self.q_prev = q_cur + dq

    def on_hit(self, h):
        if not self.gym.record:
            return
        self.cur_r += 3.0
        va = np.asarray(h["puck_velocity_after"])[:2]
        c = np.asarray(h["position"])[:2]
        va = np.asarray(self.fv(float(va[0]), float(va[1])))
        c = np.asarray(self.f(float(c[0]), float(c[1])))
        gdir = np.array([0.0 - float(c[0]), 1.5 - float(c[1])])
        gn, van = float(np.linalg.norm(gdir)), float(np.linalg.norm(va))
        if gn > 1e-6 and van > 1e-6:
            cosang = float(np.dot(va, gdir / gn)) / van
            if cosang > 0.0 and van > 0.3:
                self.cur_r += 6.0 * max(cosang * min(van / STRIKE_SPEED_REF, 1.2), 0.0)
            else:
                self.cur_r -= 2.0


class DuelGymSP:
    def __init__(self, seed=0, max_returns=20, max_actions_per_return=500, obs_mode="with_ref",
                 action_mode="residual", max_actions_total=3000, ema_alpha=None, slew=0.0, slew_yaw=0.3):
        # The policy's residual is low-pass filtered: a_f = ema * a + (1 - ema) * a_f.  With the
        # inherited 0.10 an action needs about 0.4 s to take effect, longer than a strike, and the
        # exploration noise reaches the mallet at only a quarter of its size.
        self.ema_alpha = EMA_ALPHA if ema_alpha is None else float(ema_alpha)
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        import sapien_patch  # noqa: F401  one renderer per process
        os.chdir(PKG)
        if PKG not in sys.path:
            sys.path.insert(0, PKG)
        from base_controller_v3 import BaseControllerV3
        self.base_cls = BaseControllerV3
        self.max_returns = max_returns
        self.max_actions_per_return = max_actions_per_return
        self.max_actions_total = max_actions_total   # 40 s at 25 Hz, both arms together
        self.obs_mode, self.action_mode = obs_mode, action_mode
        self.obs_dim = KIN_DIM if obs_mode == "kin" else obs_dim(obs_mode)
        self.slew, self.slew_yaw = float(slew), float(slew_yaw)
        self.task = None
        self.arms = {}
        self.last_info = {}
        self.frame_hook = None            # called after every physics step (video recording)
        self.clik_strict = os.environ.get("CLIK_STRICT", "1") != "0"
        # joint-distance gate against IK branch flips.  A real flip lies ~5 rad away in the 6 arm
        # joints, an ordinary move up to ~2.5 rad.  The earlier 1.2 froze the arm whenever the
        # next target lay further than that, because a refused step does not move it.
        self.clik_cont = float(os.environ.get("CLIK_CONT", "3.0"))
        self.ik_stat = {"ok": 0, "solver": 0, "position": 0, "orientation": 0, "continuity": 0, "exception": 0}

    def _build(self, seed):
        from envs import air_hockey_duel as tm
        args = _load_args()
        args["max_returns"] = self.max_returns
        task = tm.air_hockey_duel()
        task.setup_demo(now_ep_num=0, seed=int(seed), **args)
        return task

    def reset(self, seed):
        task = None
        for attempt in range(8):
            try:
                if self.task is not None:
                    try:
                        self.task.close_env()
                    except Exception:
                        pass
                task = self._build(int(seed) + attempt)
                break
            except Exception:  # a few seeds are physically unstable at spawn
                if attempt == 7:
                    raise
        self.task = task
        self.arms = {tag: Arm(self, tag) for tag in TAGS}
        # joint pose of both arms at the start of a rally, kept for reset_fast()
        self.q0 = {tag: task.robot.players[tag].right_entity.get_qpos().copy() for tag in TAGS}
        task._orig_step = task._step
        task._step = self._tick
        task.phase = "serve"
        task.launched = True
        task.puck_physics.set_linear_velocity(task.incoming["velocity"])
        task.puck_physics.set_angular_velocity([0, 0, task.incoming["spin_rad_s"]])
        task.velocity_initializations += 1
        self.n_ticks = 0
        self.n_actions = 0
        self.frame_hook = None
        self.end_hook = None
        self.policy, self.record = {}, False
        self._hit_seen = 0
        self._winner_rewarded = False
        return {tag: arm.obs() for tag, arm in self.arms.items()}

    def reset_fast(self, seed, incoming=None):
        """Start a new rally in the scene that is already built: new incoming puck, both arms
        back at their start pose, the task's bookkeeping cleared.  Skips close_env/setup_demo,
        which costs about as much as the rally itself.  1.6 s -> 0.05 s per rally."""
        import sapien
        task = self.task
        if incoming is not None:        # replay a serve exactly (consistency checks)
            inc = dict(incoming)
            task.rng = np.random.default_rng(int(seed))
        else:
            task.rng = np.random.default_rng(int(seed))
            inc = task.sample_incoming()
        task.incoming = inc
        p = inc["position"]
        task.puck.set_pose(sapien.Pose([float(p[0]), float(p[1]), float(p[2])]))
        task.puck_physics.set_linear_velocity(inc["velocity"])
        task.puck_physics.set_angular_velocity([0, 0, inc["spin_rad_s"]])
        for tag in TAGS:
            ent = task.robot.players[tag].right_entity
            ent.set_qpos(self.q0[tag])
            ent.set_qvel(np.zeros_like(np.asarray(ent.get_qvel(), dtype=np.float64)))
        task.shot_contact = task.goal_scored = task.conceded = False
        task.hits, task.predictions = [], []
        task.winner = None
        task.last_hit_step = -100
        task.phase = "serve"
        task.launched = True
        task.episode_steps = 0
        task.velocity_initializations += 1
        task.mallet_speed_peaks = {"right": 0.0, "left": 0.0}
        task.previous_command_velocity = {"left": np.zeros(6), "right": np.zeros(6)}
        task.command_max_acceleration = {"left": np.zeros(6), "right": np.zeros(6)}
        self.arms = {tag: Arm(self, tag) for tag in TAGS}
        self.n_ticks = 0
        self.n_actions = 0
        self.frame_hook = None
        self.end_hook = None
        self.policy, self.record = {}, False
        self._hit_seen = 0
        self._winner_rewarded = False
        return {tag: arm.obs() for tag, arm in self.arms.items()}

    # ---------------------------------------------------------------- control
    def _tick(self):
        """One physics step: both arms' joint paths, then the task's own step (physics and bookkeeping)."""
        task = self.task
        if self.n_ticks % N_SUB == 0:
            for tag in TAGS:
                self.arms[tag].act(self.policy[tag])
            self.n_actions += 1
        i = self.n_ticks % N_SUB
        for tag in TAGS:
            arm = self.arms[tag]
            task._command(tag, arm.rows[i], arm.vel[i])
        self.n_ticks += 1
        task._orig_step()
        self._after_tick()
        if self.frame_hook is not None:
            self.frame_hook()

    def _after_tick(self):
        task = self.task
        while self._hit_seen < len(task.hits):
            h = task.hits[self._hit_seen]
            self._hit_seen += 1
            self.arms[h["player"]].on_hit(h)
        if task.winner is not None and not self._winner_rewarded:
            self._winner_rewarded = True
            if self.record:
                self.arms["right"].cur_r += 10.0 if task.winner == "right" else -5.0
                self.arms["left"].cur_r += 10.0 if task.winner == "left" else -5.0

    def _rally(self, side, n0):
        """Plays until `side` (the player the puck travels to) returns it, or returns the failure."""
        task = self.task
        sign = 1 if side == "right" else -1
        for _ in range(self.max_actions_per_return):
            if self.n_actions >= self.max_actions_total:
                return "episode_cap"
            for _ in range(N_SUB):
                self._tick()
            if task.winner is not None:
                return None
            if len(task.hits) > n0:
                return None if task.hits[-1]["player"] == side else "unexpected_contact"
            v = task.puck_physics.linear_velocity
            if sign * float(v[1]) > 0.02:
                return "missed_return"     # the puck is going back without touching `side`
            # removed: dead_ball check - ball stopping no longer ends the rally
        return "timeout"

    # ---------------------------------------------------------------- episode
    def collect(self, policy, record=True):
        """One rally.  `policy` is one callable used by both arms, or a dict per arm.
        Returns (right-arm transitions, left-arm transitions, info)."""
        task = self.task
        self.policy = policy if isinstance(policy, dict) else {tag: policy for tag in TAGS}
        self.record = record
        self.buf = {tag: [] for tag in TAGS}
        for arm in self.arms.values():
            arm.cur, arm.cur_r = None, 0.0
        self._hit_seen = 0
        self._winner_rewarded = False
        failure, failed_side = None, None
        for _ in range(2 * self.max_returns + 2):
            if task.winner is not None:
                break
            if self.n_actions >= self.max_actions_total:
                failure = "episode_cap"
                break
            side = "right" if float(task.puck_physics.linear_velocity[1]) < 0 else "left"
            n0 = len(task.hits)
            failure = self._rally(side, n0)
            if task.winner is not None:   # a goal ends the rally; nobody failed to return
                break
            if failure:
                failed_side = side
                break
            expected = 1 if side == "right" else -1
            if expected * float(task.puck_physics.linear_velocity[1]) <= 0.02:
                failure, failed_side = "non_reversing_contact", side
                break
            if len(task.hits) == n0 or task.hits[-1]["player"] != side:
                failure, failed_side = "unexpected_contact", side
                break
        else:
            failure = "rally_limit"
        if self.end_hook is not None:   # the outcome is decided; the video recorder stops here
            self.end_hook()
        # let the puck finish (a goal after the last hit still counts); both arms keep acting
        for _ in range(150):
            v = np.asarray(task.puck_physics.linear_velocity)
            if (task.winner is not None or float(np.linalg.norm(v[:2])) < 0.02 or not np.all(np.isfinite(v))
                    or self.n_actions >= self.max_actions_total):
                break
            for _ in range(N_SUB):
                self._tick()
        if self.record and failure in ("missed_return", "non_reversing_contact", "dead_ball", "timeout"):
            self.arms[failed_side].cur_r -= 3.0   # the player the puck was travelling to lost the point
        hits = task.hits
        peaks = {}
        for tag in TAGS:
            speeds = [math.hypot(h["mallet_velocity"][0], h["mallet_velocity"][1])
                      for h in hits if h["player"] == tag]
            peaks[tag] = float(max(speeds, default=0.0))
        self.last_info = {
            "returns": len(hits),
            "right_returns": sum(1 for h in hits if h["player"] == "right"),
            "left_returns": sum(1 for h in hits if h["player"] == "left"),
            "winner": task.winner,
            "end": "goal" if task.winner else (failure or "rally_limit"),
            "failure": failure, "failed_side": failed_side,
            "success": _official_success(task, failure),
            "actions": self.n_actions, "ticks": self.n_ticks,
            "peak_right": peaks["right"], "peak_left": peaks["left"],
            "return_vy": [round(float(h["puck_velocity_after"][1]), 3) for h in hits if h["player"] == "right"],
        }
        if not record:
            return None, None, self.last_info
        out = []
        for tag in TAGS:
            arm = self.arms[tag]
            if arm.cur is not None:
                self.buf[tag].append((arm.cur[0], arm.cur[1], arm.cur_r - 0.01, arm.obs()))
            out.append(stack(self.buf[tag], self.obs_dim, done=True))
        return out[0], out[1], self.last_info
