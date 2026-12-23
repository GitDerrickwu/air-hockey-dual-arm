#!/usr/bin/env python3
"""Rally environment: keep the puck alive, not just one shot per ball.

Rule (agreed with the user):
    As long as the puck is still on the table it must be returned whenever it
    enters our reachable zone -- even if we already missed it once and it came
    back off a wall.  A rally ends only when the puck
      * drops into a goal, or
      * leaves the table, or
      * comes to rest where neither arm can reach.

The opponent is a perfect feeder: whenever the puck is in ITS reachable zone
and slow enough to be taken (<= 1.6 m/s) it is sent straight back into our
zone, so rally length measures our ability only.

One subtlety that cost a debugging round: the stock expert's `play_once()` runs
the world forward until it scores or concedes, which would swallow a whole
rally inside one call.  `_advance` is therefore hooked and `Abort` is raised the
moment the current shot is resolved (puck reaches the opponent, drops/leaves, or
comes back to us).
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

PKG = "/data/<USER>/robotwin_env/AUBO_i5H_AirHockey_pkg/AUBO_i5H_AirHockey"
SMALLNET = "/data/<USER>/smallnet_v3"
os.chdir(PKG)
sys.path.insert(0, PKG)
sys.path.insert(0, SMALLNET)
sys.path.insert(0, "/data1/<USER>")

import numpy as np
import sapien
import s1_common as S1

from return_zone import Zone

INTERCEPT_MAX = 1.6          # fastest ball the opponent can take
OPP_COOLDOWN_S = 0.20        # don't let the feeder hit the same pass twice
DEAD_SPEED = 0.02


def project_enter_time(p, v, zone, horizon=6.0, dt=0.01, rest=0.434,
                       friction=0.004):
    """Seconds until this puck would enter our strike zone, or None.

    Includes wall reflections (walls at |x|=0.47, y=-0.47/1.47) and the 0.434
    restitution, because the rule covers pucks that bounce a few times before
    reaching us -- a straight-line test would reject exactly those.
    """
    x, y = float(p[0]), float(p[1])
    vx, vy = float(v[0]), float(v[1])
    sp = math.hypot(vx, vy)
    if sp < 0.05:
        return None
    ux, uy = vx / sp, vy / sp
    t = 0.0
    n = int(horizon / dt)
    for _ in range(n):
        sp = max(sp - friction * dt, 0.0)
        if sp <= 0.03:
            return None
        x += ux * sp * dt
        y += uy * sp * dt
        t += dt
        if x > 0.47:
            x, ux, sp = 0.94 - x, -ux, sp * rest
        elif x < -0.47:
            x, ux, sp = -0.94 - x, -ux, sp * rest
        if y > 1.47:
            if abs(x) < 0.11 and y > 1.50:
                return None                      # went into the goal
            y, uy, sp = 2.94 - y, -uy, sp * rest
        elif y < -0.47:
            y, uy, sp = -0.94 - y, -uy, sp * rest
        if zone.our(x, y):
            return t
    return None


class Abort(Exception):
    """Raised inside play_once once the current shot has been resolved."""


def build_env(seed):
    args = S1.load_args(Path(PKG), os.path.join(PKG, "task_config"))
    from envs import air_hockey as task_module
    task = task_module.air_hockey()
    task.setup_demo(now_ep_num=0, seed=seed, **args)
    task.launched = False
    return task


class Rally:
    def __init__(self, task, zone, rng, intercept_max=INTERCEPT_MAX,
                 opp_miss_prob=0.0):
        self.opp_miss_prob = float(opp_miss_prob)
        self.task = task
        self.zone = zone
        self.rng = rng
        self.intercept_max = intercept_max
        self.opp_cool = 0.0
        self.dt = float(task.scene.get_timestep())
        self.events = []
        # provenance of the next incoming ball: the policy must not depend on
        # history, but the DATA has to cover every history that can occur.
        self.pending = "serve"
        self.bounces = 0

    # ---------------------------------------------------------------- basics
    def puck(self):
        p = np.asarray(self.task.puck.pose.p, float)
        v = np.asarray(self.task.puck_physics.linear_velocity, float)
        return p, v

    def place(self, x, y, vx, vy):
        # ALWAYS respawn at strike height: after the puck has dropped into a goal
        # its z is below the table, and reusing it makes every later ball
        # unhittable (the expert then "misses" forever).
        z = float(self.task.surface_z + self.task.PUCK_HALF_HEIGHT + 0.0005)
        self.task.puck.set_pose(sapien.Pose(np.array([x, y, z], np.float32),
                                            np.array([1.0, 0.0, 0.0, 0.0], np.float32)))
        self.task.puck_physics.set_linear_velocity(np.array([vx, vy, 0.0], np.float32))
        self.task.puck_physics.set_angular_velocity([0.0, 0.0, 0.0])
        self.task.shot_contact = False
        self.task.contact_position = None
        self.task.goal_scored = False
        self.task.conceded = False
        self.task.launched = True

    def aim_at_zone(self, from_xy, speed, bank_prob=0.0):
        """Aim into our zone; occasionally aim at a side wall so the puck banks
        in off the wall -- the '球弹了几下才进我区' case the rule covers."""
        if bank_prob > 0 and float(self.rng.random()) < bank_prob:
            side = 1.0 if float(self.rng.random()) < 0.5 else -1.0
            wall_x = 0.47 * side
            wall_y = float(self.rng.uniform(0.15, 0.75))
            d = np.array([wall_x - from_xy[0], wall_y - from_xy[1], 0.0], float)
            n = np.linalg.norm(d)
            d /= (n if n > 1e-6 else 1.0)
            return d * speed, (wall_x, wall_y)
        cells = (self.zone.cells(margin=2) or self.zone.cells(margin=1)
                 or self.zone.cells(margin=0))
        tx, ty = cells[int(self.rng.integers(0, len(cells)))]
        d = np.array([tx - from_xy[0], ty - from_xy[1], 0.0], float)
        n = np.linalg.norm(d)
        d /= (n if n > 1e-6 else 1.0)
        return d * speed, (tx, ty)

    def serve(self):
        speed = float(self.rng.uniform(0.22, 0.95))
        sx = float(self.rng.uniform(-0.32, 0.32))
        sy = float(self.rng.uniform(0.85, 1.20))
        v, aim = self.aim_at_zone((sx, sy), speed)
        self.place(sx, sy, v[0], v[1])
        self.opp_cool = 0.0
        self.pending = "serve"
        self.bounces = 0
        return {"spawn": [sx, sy], "aim": [float(aim[0]), float(aim[1])], "speed": speed}

    def opponent_return(self, at_xy, speed, bank_prob=0.0):
        v, aim = self.aim_at_zone(at_xy, speed, bank_prob=bank_prob)
        self.place(at_xy[0], at_xy[1], v[0], v[1])
        return {"from": [float(at_xy[0]), float(at_xy[1])],
                "speed": round(speed, 3), "aim": [float(aim[0]), float(aim[1])]}

    # --------------------------------------------------------------- advance
    def step_world(self):
        prev_v = np.asarray(self.task.puck_physics.linear_velocity, float)
        self.task.scene.step()
        self.task._after_step()
        if self.opp_cool > 0:
            self.opp_cool -= self.dt
        v = np.asarray(self.task.puck_physics.linear_velocity, float)
        p = np.asarray(self.task.puck.pose.p, float)
        if self.zone.on_table(p[0], p[1]) and abs(float(v[1]) - float(prev_v[1])) > 0.05:
            self.bounces += 1

    def ttc(self, p, v):
        if v[1] >= -0.03:
            return 9.9
        return (-0.075 - float(p[1])) / float(v[1])

    def classify(self, p, v):
        """One of: our_turn / opponent / goal / off_table / mid.

        The table is walled on every side; the only opening is the goal mouth.
        So a puck behind our baseline is NOT out -- it bounces off the near wall
        and comes back, and by the agreed rule it must then be returned.  Only a
        puck that has really left the table (well past the walls, or fallen in)
        ends the rally.
        """
        x, y = float(p[0]), float(p[1])
        if 1.515 < y < 1.65 and abs(x) < 0.11:
            return "goal"
        if abs(x) > 0.56 or y < -0.56 or y > 1.80 or float(p[2]) < 0.68:
            return "off_table"
        if self.zone.our(x, y) and v[1] < -0.03:
            return "our_turn"
        if self.zone.opp(x, y) and self.opp_cool <= 0:
            return "opponent"
        return "mid"

    def wait_for_our_turn(self, timeout_s, lo_ttc=0.55, hi_ttc=6.0):
        """Advance until we must play, or the rally is over.

        Returns (ready, reason); `reason` is terminal when not ready.
        """
        t, still = 0.0, 0.0
        while t < timeout_s:
            self.step_world()
            t += self.dt
            p, v = self.puck()
            speed = float(np.linalg.norm(v[:2]))
            cls = self.classify(p, v)

            if cls == "goal":
                return False, "goal"
            if cls == "off_table":
                return False, "off_table"
            if cls == "opponent" and speed <= self.intercept_max:
                if self.opp_miss_prob > 0 and float(self.rng.random()) < self.opp_miss_prob:
                    # the opponent fails to take it: the puck runs to the far
                    # wall, bounces back, and by the agreed rule we still have
                    # to return it -- this is the "对手漏了也要打回去" case.
                    self.opp_cool = 1.2
                    self.pending = "opponent_missed"
                    self.bounces = 0
                    self.events.append(("opponent_missed", {"at": [round(float(p[0]), 3),
                                                                   round(float(p[1]), 3)]}))
                    still = 0.0
                    continue
                if float(self.rng.random()) < 0.25:
                    back = float(self.rng.uniform(0.10, 0.20))
                else:
                    back = float(self.rng.uniform(0.25, 0.90))
                ev = self.opponent_return((float(p[0]), float(p[1])), back,
                                          bank_prob=0.30)
                ev["entry_speed"] = round(speed, 3)
                self.opp_cool = OPP_COOLDOWN_S
                self.events.append(("opponent", ev))
                self.pending = "opponent_return"
                self.bounces = 0
                still = 0.0
                continue
            if v[1] < -0.03 and self.zone.on_table(p[0], p[1]):
                ttc = self.ttc(p, v)
                if lo_ttc <= ttc <= hi_ttc:
                    self.prov = self.pending + ("+bounce" if self.bounces else "")
                    self.ttc_in = ttc
                    return True, "ready"
            still = 0.0
            if speed < DEAD_SPEED:
                still += self.dt
                if still > 0.8:
                    return False, "dead_ball"
            else:
                still = 0.0
        return False, "timeout"


def expert_shot(task, rally, zone):
    """Run one expert stroke and stop as soon as it is resolved."""
    p, v = rally.puck()
    task.incoming = {"position": [float(p[0]), float(p[1]), float(p[2])],
                     "velocity": [float(v[0]), float(v[1]), 0.0],
                     "speed_m_s": float(np.linalg.norm(v[:2])),
                     "approach_angle_deg": 0.0, "yaw_rad": 0.0, "spin_rad_s": 0.0}
    task.launched = False
    task.shot_contact = False
    task.contact_position = None
    task.goal_scored = False
    task.conceded = False
    task.phase = "incoming"
    # one failed plan latches plan_success=False and silently poisons every
    # later stroke ("if not self.plan_success: return").  Reset it per shot.
    task.plan_success = True

    shot = {"entry_speed": None, "entered_opp": False, "contact": False,
            "cross_speed": None}
    orig = task._advance

    def adv(count, _o=orig):
        r = _o(count)
        q = np.asarray(task.puck.pose.p, float)
        w = np.asarray(task.puck_physics.linear_velocity, float)
        speed = float(np.hypot(w[0], w[1]))
        if task.shot_contact:
            shot["contact"] = True
        cls = rally.classify(q, w)
        if (shot["contact"] and shot["cross_speed"] is None and q[1] > 0.05):
            shot["cross_speed"] = round(speed, 3)
        if not shot["entered_opp"] and cls == "opponent":
            shot["entered_opp"] = True
            shot["entry_speed"] = speed
        # a shot is resolved once the puck has left our half (or scored/left)
        if shot["contact"] and (q[1] > 0.05 or cls in ("goal", "off_table")):
            raise Abort()
        return r

    task._advance = adv
    aborted = False
    err = ""
    try:
        task.play_once()
    except Abort:
        aborted = True
    except Exception as exc:
        err = "%s: %s" % (type(exc).__name__, exc)
    finally:
        task._advance = orig
    return shot, err, aborted


def run_rally(task, zone, rng, max_returns, verbose=True, opp_miss_prob=0.0):
    rally = Rally(task, zone, rng, opp_miss_prob=opp_miss_prob)
    log = {"serve": rally.serve(), "shots": [], "end": None}
    returns = 0
    while returns < max_returns:
        ready, reason = rally.wait_for_our_turn(12.0)
        if not ready:
            log["end"] = reason
            break
        prov = getattr(rally, "prov", rally.pending)
        shot, err, aborted = expert_shot(task, rally, zone)
        rally.pending = "opponent_return" if shot["entered_opp"] else "own_shot_returned"
        rally.bounces = 0
        returns += 1
        rec = {"shot": returns - 1, "prov": prov, "contact": shot["contact"],
               "entered_opp": shot["entered_opp"],
               "entry_speed": (round(shot["entry_speed"], 3)
                               if shot["entry_speed"] else shot["cross_speed"]),
               "aborted": aborted}
        log["shots"].append(rec)
        if verbose:
            print("    shot %d [%-18s] contact=%d opp=%d v=%s%s"
                  % (returns - 1, prov, rec["contact"], rec["entered_opp"],
                     "%.2f" % rec["entry_speed"] if rec["entry_speed"] else "  - ",
                     ("  ERR:" + rec["error"][:40]) if rec.get("error") else ""),
                  flush=True)
        if err:
            # a failed plan means this stroke did not happen: the puck keeps
            # travelling and may still come back.  Count it as a miss.
            rec["error"] = err
            rec["contact"] = False
            rally.pending = "own_shot_returned"
            rally.bounces = 0
    if log["end"] is None:
        log["end"] = "max_returns"
    log["returns_made"] = returns
    log["opponent_hits"] = len([e for e in rally.events if e[0] == "opponent"])
    log["opponent_misses"] = len([e for e in rally.events if e[0] == "opponent_missed"])
    provs = {}
    for sh in log["shots"]:
        provs[sh["prov"].split("+")[0]] = provs.get(sh["prov"].split("+")[0], 0) + 1
    log["provenance"] = provs
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=60000)
    ap.add_argument("--rallies", type=int, default=5)
    ap.add_argument("--max-returns", type=int, default=8)
    ap.add_argument("--out", default="/dev/shm/fw/rally_test")
    ap.add_argument("--opp-miss-prob", type=float, default=0.28,
                    help="chance the opponent fails to take a returnable ball")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    zone = Zone()
    task = build_env(args.seed)
    home = np.asarray(task.robot.get_right_arm_jointState()[:6], float)
    for _ in range(400):
        task.robot.set_arm_joints(home.astype(np.float32), np.zeros(6, np.float32), "right")
        task.scene.step()
        task._after_step()

    rng = np.random.default_rng(args.seed + 11)
    logs = []
    for k in range(args.rallies):
        print("  rally %d" % k, flush=True)
        log = run_rally(task, zone, rng, args.max_returns,
                        opp_miss_prob=args.opp_miss_prob)
        logs.append(log)
        print("    -> shots %d  opponent_hits %d  end %s  prov %s"
              % (log["returns_made"], log["opponent_hits"], log["end"],
                 log["provenance"]), flush=True)

    lens = [l["returns_made"] for l in logs]
    print("\n=== %d rallies: shots med %.1f max %d mean %.2f ==="
          % (len(lens), float(np.median(lens)), max(lens), float(np.mean(lens))))
    print("    ended by:", [l["end"] for l in logs])
    with open(os.path.join(args.out, "rallies.json"), "w") as fh:
        json.dump(logs, fh, indent=1)


if __name__ == "__main__":
    main()
