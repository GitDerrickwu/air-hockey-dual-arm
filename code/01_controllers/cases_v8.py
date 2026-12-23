"""cases_v8.py -- can the v8 duel controller return the two balls the stock
expert whiffs on (side-wall bank, far-wall rebound)?

The stock `play_once` expert computes its intercept from a straight-line
assumption, so a ball that banks off a board is met at the wrong place and it
swings at air.  v8 was written differently: every loop iteration re-reads the
measured puck state, and a stroke that finds nothing is aborted and re-decided.
This script forces exactly those two incoming balls and records what happens.

usage: python cases_v8.py [--only NAME] [--out DIR]
"""
import os, sys, json, math, subprocess, shutil

# duel_v8_auto parses sys.argv at import time (for RECORD etc.), so present a
# plausible command line before importing instead of launching it as __main__.
OUR_ARGV = list(sys.argv)          # keep ours: the module clobbers sys.argv
sys.argv = ["cases_v8.py", "1", "70010", "cases_v8", "record"]
CTRL = os.environ.get("CTRL", "v9")   # v9 = board-aware rule controller
if CTRL == "v8":
    sys.path.insert(0, "/data1/<USER>/smallnet_v3/diag")
    import duel_v8_auto as V8      # noqa: E402
else:
    sys.path.insert(0, "/data1/<USER>")
    import duel_v9_mpc as V8       # noqa: E402

import numpy as np                 # noqa: E402
import sapien                      # noqa: E402
from PIL import Image              # noqa: E402

FPS = 25
STEPS_PER_FRAME = 10               # 250 Hz physics -> 25 fps video
PUCK_Z = 0.74 + 0.005 + 0.0005     # surface_z + puck half height

CASES = [
    # Aim solved through the right board (x=+0.428, restitution 0.434): the ball
    # leaves at 1.55 m/s, banks at y~0.80, and arrives in our zone at ~1.2 m/s.
    dict(name="A_bank_side", p0=(0.00, 1.30), v=(1.006, -1.178),
         note="crosses to the right board at y~0.80, banks, comes into our zone"),
    # Control: same arrival, no board in the way.
    dict(name="B_straight", p0=(0.05, 1.10), v=(-0.06, -0.75),
         note="plain straight incoming ball (control)"),
    # Went past our strike line (a miss), hit the near board, comes back.
    dict(name="C_rebound_behind", p0=(0.02, -0.36), v=(-0.02, -0.60),
         note="already behind us, bounces off the near board and returns"),
    # Runs away from us into the far board, comes back through a reachable x.
    dict(name="D_rebound_far", p0=(0.38, 1.20), v=(-0.10, 1.20),
         note="runs into the far board (opponent misses it), rebounds to us"),
]


class FrameSink:
    """Minimal stand-in for an imageio writer: just keep the frames."""

    def __init__(self):
        self.frames = []

    def append_data(self, img):
        self.frames.append(np.asarray(img, np.uint8))


def encode(frames, path):
    tmp = path.replace(".mp4", "_frames")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    for i, f in enumerate(frames):
        Image.fromarray(f).save(os.path.join(tmp, "%04d.png" % i))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                    "-framerate", str(FPS), "-i", os.path.join(tmp, "%04d.png"),
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "22",
                    path], check=True)
    shutil.rmtree(tmp, ignore_errors=True)


def place(task, x, y):
    pose = sapien.Pose(np.array([x, y, PUCK_Z], np.float32),
                       np.array([1.0, 0.0, 0.0, 0.0], np.float32))
    try:
        task.puck_physics.set_pose(pose)
    except Exception:
        task.puck_physics.pose = pose
    task.puck_physics.set_linear_velocity(np.zeros(3, np.float32))
    task.puck_physics.set_angular_velocity(np.zeros(3, np.float32))


def run_case(case, seed, out_dir, max_returns=4):
    V8.VID_W, V8.VID_H = 640, 1000
    # frame the whole rink: the reference videos show both boards, and the
    # far-board rebound case is invisible from the stock near-side view
    # near-vertical bird's-eye view: the table's long axis runs up the image,
    # so puck position and board contacts are easy to read off a single frame
    V8.CAM_POS = np.array([0.00, 0.28, 3.05])
    V8.CAM_TGT = np.array([0.00, 0.50, 0.74])
    task = V8.build_duel(seed)
    ctrl = V8.Controller(task)

    sink = FrameSink()
    cam = V8.add_camera(task)
    real = task.scene
    task.scene = V8.Recorder(real, cam, sink, STEPS_PER_FRAME)

    log = []
    orig_step = task._step

    def step():
        r = orig_step()
        p = np.asarray(task.puck.pose.p, float)
        v = np.asarray(task.puck_physics.linear_velocity, float)
        log.append([round(float(p[0]), 4), round(float(p[1]), 4),
                    round(float(v[0]), 4), round(float(v[1]), 4),
                    len(task.hits)])
        return r

    task._step = step

    place(task, case["p0"][0], case["p0"][1])
    task.incoming = {"position": [case["p0"][0], case["p0"][1], PUCK_Z],
                     "velocity": [case["v"][0], case["v"][1], 0.0],
                     "speed_m_s": float(np.hypot(*case["v"])),
                     "yaw_rad": 0.0, "spin_rad_s": 0.0}

    err = ""
    try:
        V8.run_rally(task, ctrl, max_returns=max_returns)
    except Exception as exc:
        err = "%s: %s" % (type(exc).__name__, exc)
        print("  exception:", err, flush=True)
    finally:
        task._step = orig_step
        task.scene = real

    hits = [dict(player=h["player"],
                 vy=round(float(h["puck_velocity_after"][1]), 3),
                 y=round(float(h["position"][1]), 3)) for h in task.hits]
    # bounce bookkeeping: a sign flip in vx is a side board, in vy an end board
    side, end = [], []
    for a, b in zip(log, log[1:]):
        if a[2] * b[2] < 0 and abs(a[2]) > 0.05:
            side.append([round(b[0], 2), round(b[1], 2)])
        if a[3] * b[3] < 0 and abs(a[3]) > 0.05:
            end.append([round(b[0], 2), round(b[1], 2)])

    path = os.path.join(out_dir, case["name"] + ".mp4")
    if sink.frames:
        encode(sink.frames, path)

    rec = {"name": case["name"], "note": case["note"], "seed": seed,
           "p0": list(case["p0"]), "v0": list(case["v"]),
           "hits": hits, "n_right_hits": sum(1 for h in hits if h["player"] == "right"),
           "n_left_hits": sum(1 for h in hits if h["player"] == "left"),
           "side_bounces": side, "end_bounces": end,
           "board_waits": task.info.get("duel", {}).get("board_waits"),
           "min_y": round(min(r[1] for r in log), 3) if log else None,
           "max_y": round(max(r[1] for r in log), 3) if log else None,
           "frames": len(sink.frames), "steps": len(log),
           "winner": task.winner, "goal": bool(task.goal_scored),
           "conceded": bool(task.conceded), "error": err}
    print("  -> right hits %d left hits %d | side bounces %s | end bounces %s | waits %s | winner %s"
          % (rec["n_right_hits"], rec["n_left_hits"], side, end,
             rec["board_waits"], task.winner), flush=True)
    try:
        task.close_env()
    except Exception:
        pass
    return rec


def main():
    only = None
    out_dir = "/dev/shm/fw/cases_v8"
    argv = OUR_ARGV
    for i, a in enumerate(argv):
        if a == "--only" and i + 1 < len(argv):
            only = argv[i + 1]
        if a == "--out" and i + 1 < len(argv):
            out_dir = argv[i + 1]
    os.makedirs(out_dir, exist_ok=True)

    summary = []
    for k, case in enumerate(CASES):
        if only and case["name"] != only:
            continue
        print("== %s  from %s at v=%s" % (case["name"], case["p0"], case["v"]),
              flush=True)
        summary.append(run_case(case, 74000 + k, out_dir))
        print(flush=True)

    json.dump(summary, open(os.path.join(out_dir, "cases.json"), "w"), indent=1)
    print("CASES_DONE", flush=True)


if __name__ == "__main__":
    main()
