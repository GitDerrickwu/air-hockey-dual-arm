#!/usr/bin/env python3
"""DAgger v2: student plays the FULL serve, expert judges, corrects on a miss.

Difference from v1 (which was too short / train-test mismatched):
  v1: student runs until ttc<=handover, expert takes over, ONLY the ~19 expert
      frames are saved. The model never sees the wait->approach context and
      learns "suddenly swing hard from a mid-state" => over-swing then collapse.
  v2: student plays the WHOLE episode (wait -> approach -> strike) and every
      frame is recorded with tag=0. At the pre-strike instant (ttc<=handover)
      a full state snapshot is taken. After the student finishes, the shot is
      judged from the recorded trajectory (contact / outgoing speed / fake-ball
      cap / conceded). If it was good, the pure student episode is kept. If it
      was a miss, the snapshot is restored and the v8 expert replays a correct
      stroke FROM THE EXACT SAME PRE-STRIKE STATE; those frames get tag=1. The
      saved episode is [student context (tag=0) + expert correction (tag=1)] --
      one complete, on-policy wait->approach->strike trajectory.

No lateral compensation anywhere: collection and (off) evaluation match.

usage (robotwin env python, policy server already up):
  python dagger_collect_v2.py --port 8777 --tag d2 --seeds 60000,60001 --handover 0.55
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import sapien

PKG = "/data/<USER>/robotwin_env/AUBO_i5H_AirHockey_pkg/AUBO_i5H_AirHockey"
SMALLNET = "/data/<USER>/smallnet_v3"
os.chdir(PKG)
sys.path.insert(0, PKG)
sys.path.insert(0, SMALLNET)

import pi05_rollout_single as R
from dagger_collect import expert_takeover, grab

SUB = R.SUB
HZ = R.HZ
GRIPPER = R.GRIPPER
HIT_Y = -0.075
INSTRUCTION = R.INSTRUCTION


# ------------------------------------------------------------ snapshot / restore
def make_snapshot(task, last_head, rec):
    """Capture the complete mutable physics + episode state at the pre-strike
    instant so the expert can replay from exactly the student's situation."""
    return {
        "puck_p": np.asarray(task.puck.pose.p, float).copy(),
        "puck_q": np.asarray(task.puck.pose.q, float).copy(),
        "puck_v": np.asarray(task.puck_physics.linear_velocity, float).copy(),
        "puck_w": np.asarray(task.puck_physics.angular_velocity, float).copy(),
        "arm_q": np.asarray(task.robot.get_right_arm_jointState()[:6], float).copy(),
        "goal_scored": bool(task.goal_scored),
        "conceded": bool(task.conceded),
        "shot_contact": bool(task.shot_contact),
        "contact_position": copy.deepcopy(getattr(task, "contact_position", None)),
        "contact_details": copy.deepcopy(getattr(task, "contact_details", None)),
        "phase": task.phase,
        "launched": bool(task.launched),
        "episode_steps": int(task.episode_steps),
        "last_head": None if last_head is None else last_head.copy(),
        "rec_len": len(rec),
    }


def restore_snapshot(task, snap):
    """Write the snapshot back into the SAME scene (no re-create, no re-serve)."""
    task.puck.set_pose(sapien.Pose(snap["puck_p"].astype(np.float32),
                                   snap["puck_q"].astype(np.float32)))
    task.puck_physics.set_linear_velocity(snap["puck_v"].astype(np.float32))
    task.puck_physics.set_angular_velocity(snap["puck_w"].astype(np.float32))
    task.robot.set_arm_joints(snap["arm_q"].astype(np.float32),
                              np.zeros(6, np.float32), "right")
    task.goal_scored = snap["goal_scored"]
    task.conceded = snap["conceded"]
    task.shot_contact = snap["shot_contact"]
    task.contact_position = snap["contact_position"]
    task.contact_details = snap["contact_details"]
    task.phase = snap["phase"]
    task.launched = snap["launched"]
    task.episode_steps = snap["episode_steps"]


# ------------------------------------------------------------ shot judgement
def judge_shot(task, traj, vout_thresh, vmax_cap):
    """Judge the student's just-finished stroke from recorded per-frame data.

    traj rows: [frame, px, py, vx, vy, contact(0/1)]
    A shot is 'good' only if it contacted, sent the puck toward the far goal at
    >= vout_thresh, used no fake (smash) speed, and did not concede.
    """
    if not task.shot_contact:
        return {"good": False, "why": "no_contact"}
    ci = None
    for i, row in enumerate(traj):
        if row[5]:
            ci = i
            break
    if ci is None:
        return {"good": False, "why": "no_contact_frame"}
    post = traj[ci + 1:ci + 3]
    if not post:
        return {"good": False, "why": "no_post_contact"}
    vout_y = float(np.median([r[4] for r in post]))
    vmax = max(float(np.hypot(r[3], r[4])) for r in traj)
    info = {"vout_y": round(vout_y, 3), "vmax": round(vmax, 3),
            "contact_frame": int(traj[ci][0])}
    if vout_y < vout_thresh:
        return dict(info, good=False, why="too_soft")
    if vmax > vmax_cap:
        return dict(info, good=False, why="fake_ball")
    if task.conceded:
        return dict(info, good=False, why="conceded")
    return dict(info, good=True, why="ok")


# ------------------------------------------------------------ episode
def run_episode(task, client, seed, args):
    R.serve(task)
    q_prev = np.asarray(task.robot.get_right_arm_jointState()[:6], float)
    queue = []
    prev_head = None
    rec = []                       # full episode: student frames tag=0, correction tag=1
    traj = []                      # [frame, px, py, vx, vy, contact]
    snap = None
    infer_times = []
    info = {"seed": seed, "handover": False, "expert": None,
            "judge": None, "corrected": False}

    # ---- phase 1: student plays the whole serve, no compensation
    for frame in range(args.steps):
        head, wrist = grab(task)
        stack = np.stack([head if prev_head is None else prev_head, head]).astype(np.uint8)
        state = R.joint_state(task)
        p = np.asarray(task.puck.pose.p, float)
        v = np.asarray(task.puck_physics.linear_velocity, float)
        ttc = (HIT_Y - float(p[1])) / float(v[1]) if float(v[1]) < -1e-4 else 9.9

        traj.append([frame, float(p[0]), float(p[1]), float(v[0]), float(v[1]),
                     int(bool(task.shot_contact))])

        # pre-strike snapshot: taken before this frame's action is issued, so
        # rec_len excludes the current frame and last_head == current head.
        if (snap is None and ttc <= args.handover and float(p[1]) > -0.30
                and len(rec) >= args.min_context):
            snap = make_snapshot(task, head, rec)
            info["handover"] = True
            info["handover_frame"] = frame
            info["handover_ttc"] = float(ttc)
            info["handover_puck"] = [float(x) for x in p]
            info["handover_state"] = [float(x) for x in state]

        if not queue:
            obs = {"observation/state": state, "observation/image": stack,
                   "observation/wrist_image": wrist, "prompt": INSTRUCTION}
            out = client.infer(obs)
            infer_times.append(float(out.get("infer_s", 0.0)))
            chunk = np.asarray(out["actions"], dtype=np.float32)
            queue = [chunk[i] for i in range(min(args.replan, chunk.shape[0]))]

        action = queue.pop(0)
        q_prev = R.push_action(task, action, q_prev)

        nxt = queue[0] if queue else action
        act = np.concatenate([np.asarray(nxt[:6], float), [GRIPPER]]).astype(np.float32)
        rec.append({"image": stack.copy(), "wrist": wrist.copy(),
                    "state": state.copy(), "action": act, "tag": 0})
        prev_head = head

        if task.goal_scored or task.conceded:
            break

    student_frames = len(rec)
    judgement = judge_shot(task, traj, args.vout_thresh, args.vmax_cap)
    info["judge"] = judgement
    info["student_contact"] = bool(task.shot_contact)
    info["student_scored"] = bool(task.goal_scored)
    info["student_conceded"] = bool(task.conceded)

    need_correct = (not judgement["good"]) and snap is not None
    if args.always_correct and snap is not None:
        need_correct = True

    # ---- phase 2: if the student missed, restore and let the expert demo
    if need_correct:
        restore_snapshot(task, snap)
        p = np.asarray(task.puck.pose.p, float)
        v = np.asarray(task.puck_physics.linear_velocity, float)
        info["restore_puck"] = [float(x) for x in p]
        info["restore_v"] = [float(x) for x in v]
        # sanity: restored state must actually be incoming
        if float(v[1]) < -0.02:
            tap, ex = expert_takeover(task)
            info["expert"] = ex
            info["corrected"] = True
            # discard the student's post-snapshot frames (the bad stroke)
            del rec[snap["rec_len"]:]
            prev_h = snap["last_head"]
            n = len(tap.cmd)
            n_view = len(tap.views)
            for j in range(n_view):
                vh, vw = tap.views[j]
                s = min((j + 1) * SUB - 1, n - 1)
                cmd = np.asarray(tap.cmd[s], float)
                q_s = np.asarray(tap.qall[s], float)
                st = np.concatenate([q_s, [GRIPPER]]).astype(np.float32)
                act = np.concatenate([cmd[:6], [GRIPPER]]).astype(np.float32)
                img2 = np.stack([prev_h, vh]).astype(np.uint8)
                rec.append({"image": img2, "wrist": vw.copy(),
                            "state": st, "action": act, "tag": 1})
                prev_h = vh
            info["expert_frames"] = n_view
        else:
            info["corrected"] = False
            info["restore_rejected"] = "not_incoming"
    else:
        # good shot: keep the pure student episode, drop nothing
        pass

    p = np.asarray(task.puck.pose.p, float)
    info.update(contact=bool(getattr(task, "shot_contact", False)),
                scored=bool(getattr(task, "goal_scored", False)),
                conceded=bool(getattr(task, "conceded", False)),
                end=[float(p[0]), float(p[1])],
                frames=len(rec), student_frames=student_frames,
                expert_frames_added=sum(1 for r in rec if r["tag"] == 1),
                infer_ms=(round(1000 * float(np.mean(infer_times)), 1) if infer_times else None))
    return info, rec


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--tag", default="d2")
    ap.add_argument("--seeds", default="60000,60001,60002")
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--replan", type=int, default=5)
    ap.add_argument("--handover", type=float, default=0.55)
    ap.add_argument("--vout-thresh", type=float, default=0.6,
                    help="min outgoing puck speed (m/s) toward the far goal to count as good")
    ap.add_argument("--vmax-cap", type=float, default=2.5,
                    help="puck peak speed above this = fake smash, always correct")
    ap.add_argument("--min-context", type=int, default=10,
                    help="min student frames before a snapshot is allowed")
    ap.add_argument("--always-correct", action="store_true",
                    help="debug: always replay the expert even for good student shots")
    ap.add_argument("--save-frames", action="store_true")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    out = Path("/dev/shm/fw/dagger") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    client = R.PolicyClient("127.0.0.1", args.port)
    rows = []
    for seed in seeds:
        task = R.build_env(seed)
        rec = []
        try:
            info, rec = run_episode(task, client, seed, args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            info = {"seed": seed, "error": "%s:%s" % (type(e).__name__, str(e)[:200])}
        finally:
            try:
                task.close_env(clear_cache=True)
            except Exception:
                pass
        rows.append(info)
        if args.save_frames and rec:
            np.savez_compressed(
                out / ("seed_%d.npz" % seed),
                image=np.stack([r["image"] for r in rec]),
                wrist=np.stack([r["wrist"] for r in rec]),
                state=np.stack([r["state"] for r in rec]).astype(np.float32),
                action=np.stack([r["action"] for r in rec]).astype(np.float32),
                tag=np.array([r["tag"] for r in rec], np.int8),
                seed=seed)
        print("dagger2 seed %d: %s" % (seed, json.dumps(info)), flush=True)

    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    n = len(rows)
    cor = sum(1 for r in rows if r.get("corrected"))
    good = sum(1 for r in rows if (r.get("judge") or {}).get("good"))
    print("=== dagger2 done: %d eps, good %d, corrected %d ===" % (n, good, cor), flush=True)


if __name__ == "__main__":
    main()
