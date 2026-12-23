"""Duel gym for training and evaluating an MLP that controls the near (right) arm.

Right arm: MLP -> task-space mallet target -> CLIK (mplib) -> accel-limited joint
path -> 25 Hz (10 physics substeps per action) through the duel task's own
command path.  Left arm: the package's built-in scripted controller (opponent).

One episode is one rally from the serve to a goal, a miss, a stalled puck or the
return limit, with the same bookkeeping as air_hockey_duel.play_once.  The policy
keeps acting at 25 Hz while the opponent plays its return: the scripted
controller steps the scene through task._step, which is hooked to apply the
policy's current joint path first.
"""
import math
import os
import sys

import numpy as np

ROOT = os.environ.get("AH_ROOT", "/data/home/ah")
PKG = os.environ.get("AH_PKG") or os.path.join(ROOT, "pkg", "AUBO_i5H_AirHockey")

MALLET_FROM_EE = np.array([-0.0002, 0.0, -0.1855])
BASE_P = np.array([0.30, -0.78, 0.65])
MALLET_Z = 0.7514
CTRL_DT = 0.04
N_SUB = 10
VEL_LIM = np.array([3.892084231947355] * 3 + [4.136430327226561] * 3)
ACC_LIM = np.array([8.0, 8.0, 8.0, 12.0, 12.0, 12.0])
EMA_ALPHA = 0.10
RES_LIM_XY = 0.05
RES_LIM_XY_STRIKE = 0.02
RES_LIM_YAW = 0.10
STRIKE_SPEED_REF = 0.9

# normalization, same as hockey_gym_v3.norm_obs_v3
P_X, P_Y = (-0.5, 0.5), (-0.5, 1.5)
P_V, SPIN = 2.0, 12.0
M_X, M_Y = (-0.30, 0.28), (-0.28, -0.005)
M_V = 1.6

RAW_DIM = 13          # puck 5 + mallet 5 + base ref 2 + strike flag
ACT_DIM = 3


def norm_obs(raw):
    x = np.asarray(raw, dtype=np.float32).copy()
    x[0] = x[0] / ((P_X[1] - P_X[0]) / 2)
    x[1] = (x[1] - 0.5) / ((P_Y[1] - P_Y[0]) / 2)
    x[2] /= P_V
    x[3] /= P_V
    x[4] /= SPIN
    x[5] = (x[5] - 0.01) / ((M_X[1] - M_X[0]) / 2)
    x[6] = (x[6] + 0.14) / ((M_Y[1] - M_Y[0]) / 2)
    x[7] /= M_V
    x[8] /= M_V
    x[9] /= np.pi
    x[10] = (x[10] - 0.01) / ((M_X[1] - M_X[0]) / 2)
    x[11] = (x[11] + 0.14) / ((M_Y[1] - M_Y[0]) / 2)
    return x


def obs_dim(obs_mode):
    return RAW_DIM if obs_mode == "with_ref" else 10


def _official_success(task, failure):
    hits = task.hits
    return bool(len(hits) >= 4 and {h["player"] for h in hits} == {"left", "right"}
                and failure is None
                and all(a["player"] != b["player"] for a, b in zip(hits, hits[1:]))
                and all(h["puck_velocity_after"][1] * (1 if h["player"] == "right" else -1) > 0.1
                        for h in hits))


def _load_args():
    import yaml
    with open(os.path.join(PKG, "task_config", "air_hockey_duel.yml"), "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["task_name"] = "air_hockey_duel"
    args["task_config"] = "air_hockey_duel"
    with open(os.path.join(PKG, "task_config", "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        registry = yaml.load(f.read(), Loader=yaml.FullLoader)

    def load_cfg(p):
        with open(p, "r", encoding="utf-8") as fh:
            return yaml.load(fh.read(), Loader=yaml.FullLoader)

    emb = args["embodiment"]
    args["left_robot_file"] = registry[emb[0]]["file_path"]
    args["right_robot_file"] = registry[emb[0]]["file_path"]
    args["dual_arm_embodied"] = True
    args["left_embodiment_config"] = load_cfg(os.path.join(PKG, args["left_robot_file"], "config.yml"))
    args["right_embodiment_config"] = load_cfg(os.path.join(PKG, args["right_robot_file"], "config.yml"))
    args["save_data"] = False
    args["render_freq"] = 0
    args["need_plan"] = True
    return args


class DuelGym:
    def __init__(self, seed=0, max_returns=20, max_actions_per_return=150,
                 obs_mode="with_ref", action_mode="residual", max_actions_total=900):
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        import sapien_patch  # noqa: F401  one renderer per process
        os.chdir(PKG)
        if PKG not in sys.path:
            sys.path.insert(0, PKG)
        from base_controller_v3 import BaseControllerV3
        self.base = BaseControllerV3()
        self.max_returns = max_returns
        self.max_actions_per_return = max_actions_per_return
        self.max_actions_total = max_actions_total   # whole-episode cap: 36 s at 25 Hz
        self.obs_mode = obs_mode
        self.action_mode = action_mode
        self.obs_dim = obs_dim(obs_mode)
        self.task = None
        self.last_info = {}
        self._mallet_body = None
        # IK diagnostics: acceptance counters; CLIK_STRICT=0 drops the orientation and
        # continuity checks (as the earlier duel_eval did), DEBUG=1 prints every action.
        self.clik_strict = os.environ.get("CLIK_STRICT", "1") != "0"
        # joint-distance gate against IK branch flips (a real flip changes several
        # joints by more than ~2 rad); 0.5 was too tight for far targets
        self.clik_cont = float(os.environ.get("CLIK_CONT", "1.2"))
        # A/B switches against the earlier lab implementation of the duel eval:
        # ACC_LIMIT=1 adds the trapezoid joint-acceleration limit; FREEZE_OPP=1 holds the
        # right arm still while the scripted opponent plays its return.
        self.acc_limit = os.environ.get("ACC_LIMIT", "0") == "1"
        self.freeze_opp = os.environ.get("FREEZE_OPP", "0") == "1"
        self._frozen = False
        self.debug = os.environ.get("DEBUG", "0") == "1"
        self.ik_stat = {"ok": 0, "solver": 0, "position": 0, "orientation": 0,
                        "continuity": 0, "exception": 0}
        self._ik_fail = ""

    # ------------------------------------------------------------------ scene
    def _build(self, seed):
        from envs import air_hockey_duel as tm
        args = _load_args()
        args["max_returns"] = self.max_returns
        task = tm.air_hockey_duel()
        task.setup_demo(now_ep_num=0, seed=int(seed), **args)
        return task

    def _setup_ik(self):
        import mplib
        task = self.task
        planner = task.robot.right_planner.planner
        self.pm = planner.pinocchio_model
        self.link_id = planner.move_group_link_id
        self.idx = list(planner.move_group_joint_indices)
        self.base_q = task.robot.right_entity.get_qpos().copy()
        self.root = task.robot.right_entity.pose
        lim = np.asarray(self.pm.get_joint_limits(), dtype=np.float64)
        if lim.shape == (len(self.base_q), 1, 2):
            self.q_min, self.q_max = lim[:, 0, 0], lim[:, 0, 1]
        elif lim.shape == (2, len(self.base_q)):
            self.q_min, self.q_max = lim[0], lim[1]
        else:
            self.q_min = np.full(len(self.base_q), -3.14)
            self.q_max = np.full(len(self.base_q), 3.14)
        self.tool_quat = np.asarray(task.embodiment_config["tool_quat"], dtype=np.float64)
        self.mplib = mplib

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
            except Exception as exc:  # a few seeds are physically unstable at spawn
                if attempt == 7:
                    raise
        self.task = task
        self._setup_ik()
        self.base.reset()
        self._install_hook()
        import sapien
        self._mallet_body = task.mallets["right"].find_component_by_type(
            sapien.physx.PhysxRigidDynamicComponent)
        task.phase = "serve"
        task.launched = True
        task.puck_physics.set_linear_velocity(task.incoming["velocity"])
        task.puck_physics.set_angular_velocity([0, 0, task.incoming["spin_rad_s"]])
        task.velocity_initializations += 1
        self.n_ticks = 0
        self.n_actions = 0
        self._a_f = np.zeros(3)
        self._v_prev = np.zeros(6)
        self._q_prev = np.asarray(task.robot.get_right_arm_jointState()[:6], dtype=np.float64)
        self._ref = (self.base.ready.copy(), 0.0, "WAIT")
        self.rows = np.zeros((N_SUB, 6))
        self.vel = np.zeros((N_SUB, 6))
        self._hit_seen = 0
        self._winner_rewarded = False
        return self._obs()

    def _install_hook(self):
        task = self.task
        if not hasattr(task, "_orig_step"):
            task._orig_step = task._step
            task._orig_return = task._return
        task._step = self._tick

    # ---------------------------------------------------------------- control
    def _mallet_yaw(self):
        import transforms3d as t3d
        q_ee = self.task.robot.get_right_ee_pose()[3:7]
        q_rel = t3d.quaternions.qmult(q_ee, t3d.quaternions.qconjugate(self.tool_quat))
        return float(t3d.euler.quat2euler(q_rel)[2])

    def _obs(self):
        task = self.task
        p = task.puck.pose.p
        v = task.puck_physics.linear_velocity
        w = task.puck_physics.angular_velocity
        m = task.mallets["right"].pose.p
        mv = self._mallet_body.linear_velocity
        ref_xy, _, phase = self._ref
        raw = norm_obs([float(p[0]), float(p[1]), float(v[0]), float(v[1]),
                        float(w[2]) if len(w) > 2 else 0.0,
                        float(m[0]), float(m[1]), float(mv[0]), float(mv[1]),
                        self._mallet_yaw(),
                        float(ref_xy[0]), float(ref_xy[1]), 1.0 if phase == "STRIKE" else 0.0])
        return raw if self.obs_mode == "with_ref" else raw[:10]

    def _clik(self, mallet_xy, yaw):
        """Closed-loop IK for the full EE pose.  Accepts only position < 2 mm,
        orientation < 0.1 rad and joint continuity < self.clik_cont rad; otherwise returns None."""
        import transforms3d as t3d
        import sapien
        ee_world = np.array([mallet_xy[0] - MALLET_FROM_EE[0],
                             mallet_xy[1] - MALLET_FROM_EE[1],
                             MALLET_Z - MALLET_FROM_EE[2]])
        quat_world = t3d.quaternions.qmult(t3d.euler.euler2quat(0, 0, yaw), self.tool_quat)
        ee_base = ee_world - BASE_P
        pose_obj = self.mplib.Pose(p=ee_base.tolist(), q=list(map(float, quat_world)))
        q_init = self.base_q.copy()
        q_init[self.idx] = self._q_prev
        try:
            out = self.pm.compute_IK_CLIK_JL(self.link_id, pose_obj, q_init.astype(np.float64),
                                             self.q_min.astype(np.float64),
                                             self.q_max.astype(np.float64),
                                             eps=1e-4, max_iter=100, dt=0.1, damp=1e-8)
        except Exception:
            self.ik_stat["exception"] += 1
            self._ik_fail = "exception"
            return None
        q_full = np.asarray(out[0], dtype=np.float64).ravel()
        ok = bool(out[1]) if len(out) > 1 else True
        if len(q_full) != len(self.base_q) or not ok:
            self.ik_stat["solver"] += 1
            self._ik_fail = "solver"
            return None
        self.base_q[self.idx] = q_full[self.idx]
        self.pm.compute_forward_kinematics(self.base_q)
        pose = self.pm.get_link_pose(self.link_id)
        world = (self.root * sapien.Pose(pose.p, pose.q)).p
        if np.linalg.norm(np.asarray(world) - ee_world) > 2e-3:
            self.ik_stat["position"] += 1
            self._ik_fail = "position"
            return None
        if self.clik_strict:
            q_fk = np.asarray([pose.q[3], pose.q[0], pose.q[1], pose.q[2]])
            q_cmd = np.asarray([quat_world[3], quat_world[0], quat_world[1], quat_world[2]])
            dot = abs(float(np.dot(q_fk / np.linalg.norm(q_fk), q_cmd / np.linalg.norm(q_cmd))))
            if 2 * np.arccos(min(dot, 1.0)) > 0.1:
                self.ik_stat["orientation"] += 1
                self._ik_fail = "orientation"
                return None
            if np.linalg.norm(q_full[self.idx] - self._q_prev) > self.clik_cont:
                self.ik_stat["continuity"] += 1
                self._ik_fail = "continuity"
                return None
        self.ik_stat["ok"] += 1
        return q_full[self.idx]

    def _target(self, a, ref_xy, ref_yaw, phase):
        if self.action_mode == "residual":
            r_lim = RES_LIM_XY_STRIKE if phase == "STRIKE" else RES_LIM_XY
            res = a * np.array([r_lim, r_lim, RES_LIM_YAW])
            target = np.array([ref_xy[0], ref_xy[1]]) + res[:2]
            yaw = float(ref_yaw + res[2])
        else:  # absolute mallet target inside the arm's workspace
            cx, cy = (M_X[0] + M_X[1]) / 2, (M_Y[0] + M_Y[1]) / 2
            hx, hy = (M_X[1] - M_X[0]) / 2, (M_Y[1] - M_Y[0]) / 2
            target = np.array([cx + a[0] * hx, cy + a[1] * hy])
            yaw = float(a[2] * np.pi)
        target[0] = float(np.clip(target[0], M_X[0], M_X[1]))
        target[1] = float(np.clip(target[1], M_Y[0], M_Y[1]))
        return target, float(np.clip(yaw, -np.pi, np.pi))

    def _begin_action(self):
        task = self.task
        p, v = task.puck.pose.p, task.puck_physics.linear_velocity
        recover = bool(task.shot_contact and float(v[1]) > 0.02)
        ref_xy, ref_yaw, phase, _ = self.base.ref([float(p[0]), float(p[1])],
                                                  [float(v[0]), float(v[1])], recover=recover)
        self._ref = (ref_xy, ref_yaw, phase)
        obs = self._obs()
        a = np.clip(np.asarray(self.policy(obs), dtype=np.float64).ravel(), -1.0, 1.0)
        if self.record:
            if self._cur is not None:
                r = self._cur_r - 0.01 - 0.01 * float(np.abs(a - self._cur[1]).sum())
                self.buf.append((self._cur[0], self._cur[1], r, obs))
            self._cur_r = 0.0
            self._cur = (obs, a.copy())
        self.n_actions += 1
        self._a_f = EMA_ALPHA * a + (1 - EMA_ALPHA) * self._a_f
        target, yaw = self._target(self._a_f, ref_xy, ref_yaw, phase)
        q_t = self._clik(target, yaw)
        ik_ok = q_t is not None
        if q_t is None:
            q_t = self._q_prev
        if self.debug:
            m = task.mallets["right"].pose.p
            print("t=%.2f a=%3d %-8s puck=(%.3f,%.3f|%.2f,%.2f) mallet=(%.3f,%.3f) ref=(%.3f,%.3f) "
                  "tgt=(%.3f,%.3f) ik=%s" % (
                      self.n_ticks / 250.0, self.n_actions, phase, p[0], p[1], v[0], v[1], m[0], m[1],
                      ref_xy[0], ref_xy[1], target[0], target[1], "ok" if ik_ok else self._ik_fail),
                  flush=True)
        q_cur = np.asarray(task.robot.get_right_arm_jointState()[:6], dtype=np.float64)
        v_lim = VEL_LIM * 0.98
        rows = np.empty((N_SUB, len(q_cur)))
        vel = np.empty((N_SUB, len(q_cur)))
        if self.acc_limit:
            # trapezoid: joint velocity may change at most ACC_LIM * dt per action
            v_des = np.clip((q_t - q_cur) / CTRL_DT, -v_lim, v_lim)
            v_start = np.clip(self._v_prev, -v_lim, v_lim)
            v_end = np.clip(v_des, v_start - ACC_LIM * 0.95 * CTRL_DT,
                            v_start + ACC_LIM * 0.95 * CTRL_DT)
            q_i = q_cur.copy()
            for i in range(N_SUB):
                v_i = v_start + (v_end - v_start) * (i / (N_SUB - 1))
                vel[i] = v_i
                rows[i] = q_i
                q_i = q_i + v_i * (CTRL_DT / N_SUB)
            self._q_prev = q_i.copy()
            self._v_prev = v_end
        else:
            # one velocity-limited joint segment from the measured joints
            dq = np.clip(q_t - q_cur, -v_lim * CTRL_DT, v_lim * CTRL_DT)
            for i in range(N_SUB):
                rows[i] = q_cur + dq * (i / (N_SUB - 1))
                vel[i] = dq / CTRL_DT
            self._q_prev = (q_cur + dq).copy()
            self._v_prev = dq / CTRL_DT
        self.rows, self.vel = rows, vel

    def _tick(self):
        """One physics step: apply the policy's joint path for the right arm, then
        run the task's own step (opponent background paths, physics, bookkeeping)."""
        task = self.task
        if self._frozen:  # the arm keeps its last drive targets, as in the earlier eval
            self.n_ticks += 1
            task._orig_step()
            self._after_tick()
            return
        if self.n_ticks % N_SUB == 0:
            self._begin_action()
        i = self.n_ticks % N_SUB
        task._command("right", self.rows[i], self.vel[i])
        self.n_ticks += 1
        task._orig_step()
        self._after_tick()

    def _after_tick(self):
        task = self.task
        while self._hit_seen < len(task.hits):
            h = task.hits[self._hit_seen]
            self._hit_seen += 1
            if h["player"] == "right" and self.record:
                self._cur_r += 3.0
                va = np.asarray(h["puck_velocity_after"])[:2]
                c = np.asarray(h["position"])[:2]
                gdir = np.array([0.0 - float(c[0]), 1.5 - float(c[1])])
                gn, van = float(np.linalg.norm(gdir)), float(np.linalg.norm(va))
                if gn > 1e-6 and van > 1e-6:
                    cosang = float(np.dot(va, gdir / gn)) / van
                    if cosang > 0.0 and van > 0.3:
                        self._cur_r += 6.0 * max(cosang * min(van / STRIKE_SPEED_REF, 1.2), 0.0)
                    else:
                        self._cur_r -= 2.0
        if task.winner is not None and not self._winner_rewarded:
            self._winner_rewarded = True
            if self.record:
                self._cur_r += 10.0 if task.winner == "right" else -5.0

    def _policy_return(self):
        task = self.task
        n0 = len(task.hits)
        for _ in range(self.max_actions_per_return):
            if self.n_actions >= self.max_actions_total:
                return "episode_cap"
            for _ in range(N_SUB):
                self._tick()
            if task.winner is not None:
                return None
            if len(task.hits) > n0 and task.hits[-1]["player"] == "right":
                return None
            v = task.puck_physics.linear_velocity
            if float(v[1]) > 0.02:
                return "missed_return"
            # removed: dead_ball check - ball stopping no longer ends the rally
        return "timeout"

    def _opponent_return(self):
        task = self.task
        v = np.asarray(task.puck_physics.linear_velocity)
        if float(np.linalg.norm(v[:2])) < 0.05 or abs(float(v[1])) < 0.05:
            return "stalled_puck"   # the scripted controller cannot plan for a stalled puck
        n0 = len(task.hits)
        self._frozen = self.freeze_opp
        try:
            task._orig_return("left")
        except Exception as exc:  # controller failures end the rally, not the run
            return "opponent_error: %s" % str(exc)[:60]
        finally:
            self._frozen = False
        v = np.asarray(task.puck_physics.linear_velocity)
        if not np.all(np.isfinite(v)):
            return "nan_state"
        if task.winner is not None:
            return None
        if len(task.hits) == n0:
            return "opponent_missed"
        return None

    # ---------------------------------------------------------------- episode
    def collect(self, policy, record=True):
        task = self.task
        self.policy = policy
        self.record = record
        self.buf = []
        self._cur = None
        self._cur_r = 0.0
        self.n_actions = 0
        self._hit_seen = 0
        self._winner_rewarded = False
        failure = None
        for _ in range(2 * self.max_returns + 2):
            if task.winner is not None:
                break
            if self.n_actions >= self.max_actions_total:
                failure = "episode_cap"
                break
            tag = "right" if float(task.puck_physics.linear_velocity[1]) < 0 else "left"
            before = len(task.hits)
            failure = self._policy_return() if tag == "right" else self._opponent_return()
            if failure:
                break
            expected = 1 if tag == "right" else -1
            if expected * float(task.puck_physics.linear_velocity[1]) <= 0.02:
                failure = "non_reversing_contact"
                break
            if len(task.hits) == before or task.hits[-1]["player"] != tag:
                failure = "unexpected_contact"
                break
        # let the puck finish (goal or stop); the policy keeps acting
        for _ in range(150):
            v = np.asarray(task.puck_physics.linear_velocity)
            if (task.winner is not None or float(np.linalg.norm(v[:2])) < 0.02 or not np.all(np.isfinite(v))
                    or self.n_actions >= self.max_actions_total):
                break
            for _ in range(N_SUB):
                self._tick()
        hits = task.hits
        n_right = sum(1 for h in hits if h["player"] == "right")
        speeds = [math.hypot(h["mallet_velocity"][0], h["mallet_velocity"][1])
                  for h in hits if h["player"] == "right"]
        self.last_info = {
            "returns": len(hits), "right_returns": n_right,
            "winner": task.winner,
            "end": task.winner and "goal" or (failure or "rally_limit"),
            "failure": failure,
            "success": _official_success(task, failure),
            "actions": self.n_actions, "ticks": self.n_ticks,
            "peak_right": float(max(speeds, default=0.0)),
            "return_vy": [round(float(h["puck_velocity_after"][1]), 3)
                          for h in hits if h["player"] == "right"],
        }
        if record:
            if self._cur is not None:
                self.buf.append((self._cur[0], self._cur[1], self._cur_r - 0.01, self._obs()))
            return self._stack(done=True), self.last_info
        return None, self.last_info

    def _stack(self, done=False):
        if not self.buf:
            z = np.zeros((0, self.obs_dim), dtype=np.float32)
            return dict(obs=z, act=np.zeros((0, ACT_DIM), dtype=np.float32), rew=np.zeros(0, dtype=np.float32),
                        next=z, done=np.zeros(0, dtype=np.float32))
        obs = np.stack([b[0] for b in self.buf]).astype(np.float32)
        act = np.stack([b[1] for b in self.buf]).astype(np.float32)
        rew = np.asarray([b[2] for b in self.buf], dtype=np.float32)
        nxt = np.stack([b[3] for b in self.buf]).astype(np.float32)
        d = np.zeros(len(obs), dtype=np.float32)
        if done:
            d[-1] = 1.0
        return dict(obs=obs, act=act, rew=rew, next=nxt, done=d)
