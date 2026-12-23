"""Base controller v3: per-step analytic reference generator (port of the expert
counterattack logic in air_hockey.play_once).

Pure function of the puck state — no sim dependency, unit-testable.
Phases:
  WAIT     tau > 1.2 s or puck not approaching          -> ready position, nominal yaw
  APPROACH 0.30 < tau <= 1.2                            -> hold at sweep start (recomputed)
  STRIKE   0 < tau <= 0.30                              -> sinusoid sweep, velocity peaks at contact
  RECOVER  after contact (gym passes recover=True)      -> ready position

Geometry: mallet center at contact C = intercept - R_EFF * n (n = swing normal);
sweep starts at S = C - (L/2) * n and crosses C at u = 0.5 (mid-sweep), where the
sinusoid profile peaks (v_contact = L*pi/(2*tau_s) ~ 0.79 m/s with L=0.15, tau_s=0.30).
Reference yaw = swing-direction angle - pi/2 (face toward swing), clipped to [-pi, pi].
"""
import math
import numpy as np

HIT_Y = -0.075
FAR_END = 1.5
AIM_X = 0.0
READY = np.array([0.035, -0.232])
MALLET_R = 0.05
PUCK_R = 0.03
R_EFF = MALLET_R * math.cos(math.pi / 16) + PUCK_R      # 0.079
L_STROKE = 0.15
TAU_S = 0.30
TAU_GATE = 1.2
RETURN_SPEED = 0.72


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class BaseControllerV3:
    def __init__(self, ready_xy=None, face_offset=math.pi / 2, aim_lead=0.0):
        self.ready = np.array(ready_xy if ready_xy is not None else READY, dtype=np.float64)
        self.face_offset = face_offset
        self.aim_lead = aim_lead
        self.phase = "WAIT"

    def reset(self):
        self.phase = "WAIT"

    def ref(self, p, v, recover=False):
        """p, v: puck planar position/velocity (2-dim). Returns
        (ref_xy (2,), ref_yaw (rad), phase (str), meta (dict))."""
        p = np.asarray(p[:2], dtype=np.float64)
        v = np.asarray(v[:2], dtype=np.float64)
        vy = float(v[1])
        speed = float(np.linalg.norm(v))
        approaching = vy < -0.05
        tau = (HIT_Y - float(p[1])) / vy if approaching else None
        if recover or not approaching or tau is None or tau <= 0 or speed < 0.02:
            self.phase = "RECOVER" if (recover or self.phase == "STRIKE") else "WAIT"
            return self.ready.copy(), 0.0, self.phase, {}

        if tau > TAU_GATE:
            self.phase = "WAIT"
            return self.ready.copy(), 0.0, self.phase, {}

        # intercept + swing normal (expert formulas)
        intercept = p + v * tau
        intercept[0] = float(np.clip(intercept[0], -0.42, 0.42))
        aim_x = AIM_X - self.aim_lead * float(v[0])   # lead-compensate lateral
        toward_goal = np.array([aim_x - intercept[0], FAR_END - HIT_Y])
        toward_goal /= np.linalg.norm(toward_goal)
        desired = toward_goal * RETURN_SPEED
        normal = desired - v
        normal[1] = float(normal[1])  # keep planar
        n_norm = float(np.linalg.norm(normal))
        if n_norm < 1e-6:
            self.phase = "WAIT"
            return self.ready.copy(), 0.0, self.phase, {}
        n = normal / n_norm

        contact = intercept - R_EFF * n               # mallet center at contact

        # FIXED stroke (v3 G1 base: constant L and sweep timing -> reliable contact)
        L = L_STROKE
        tau_s = TAU_S
        start = contact - (L / 2) * n                 # sweep start (contact at u=0.5)

        if tau > tau_s:
            self.phase = "APPROACH"
            ref = start
            meta = {"tau": tau, "intercept": intercept.tolist(), "normal": n.tolist()}
        else:
            self.phase = "STRIKE"
            u = float(np.clip((tau_s - tau) / tau_s, 0.0, 1.0))
            sweep = (L / 2) * (1.0 - math.cos(math.pi * u))   # 0 -> L, peak vel at u=0.5
            ref = start + n * sweep
            meta = {"tau": tau, "u": u, "intercept": intercept.tolist(),
                    "normal": n.tolist(), "v_contact": L * math.pi / (2 * tau_s)}
        ref[0] = float(np.clip(ref[0], -0.30, 0.28))
        ref[1] = float(np.clip(ref[1], -0.28, -0.005))
        theta = math.atan2(n[1], n[0])
        ref_yaw = float(_wrap(theta - self.face_offset))
        return ref, ref_yaw, self.phase, meta
