"""Record self-play rallies to an mp4 (1280x720, 25 fps, 2x slow motion).

Usage: python record_sp.py <ckpt|base|fanbase> <out.mp4> [n_pick] [n_try] [seed0] [title] [mlp_side]
  mlp_side: both (default) or right -> which arms use the network; the others use the analytic
  base.  Checkpoints come in two kinds: the residual ones of train_duel/train_sp (one network,
  key "sac") and the direct-target ones of distill/train_abs (one network per arm, key "nets").
  "base" is the hand-written controller unchanged, "fanbase" the same with its target moved
  into the arm's reach.
The first n_try seeds are played without rendering; the n_pick longest rallies (goals count
extra) are then replayed with the camera.  Frames are captured every 5 physics steps.

SAPIEN cameras look along their local +x with +y left and +z up (as in envs/camera/camera.py).
"""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.environ.get("AH_ROOT", "/data/home/ah"))
from abs_ctl import KIN_DIM, base_from_obs  # noqa: E402
from duel_gym import ACT_DIM  # noqa: E402
from duel_gym_sp import DuelGymSP  # noqa: E402
from train_duel import make_actor  # noqa: E402

W, H, FPS, TICKS_PER_FRAME, MAX_FRAMES = 1280, 720, 25, 5, 1800
FOVY, EYE, TARGET = 0.60, (-2.05, 0.5, 3.05), (0.0, 0.5, 0.70)

ck_path, out_path = sys.argv[1], sys.argv[2]
n_pick = int(sys.argv[3]) if len(sys.argv) > 3 else 2
n_try = int(sys.argv[4]) if len(sys.argv) > 4 else 12
seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 70000
title = sys.argv[6] if len(sys.argv) > 6 else "air hockey duel"
side = sys.argv[7] if len(sys.argv) > 7 else "both"
out_path = os.path.abspath(out_path)   # the gym changes the working directory to the package
os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

import imageio  # noqa: E402
import sapien  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

torch.set_num_threads(1)
ck = torch.load(ck_path, map_location="cpu") if ck_path not in ("base", "fanbase") else None
KIN = ck_path == "fanbase" or (ck is not None and "nets" in ck)     # direct-target networks?
ema = (ck.get("args") or {}).get("ema", 0.1 if not KIN else 1.0) if ck else (1.0 if KIN else 0.1)
print("checkpoint kind:", "direct target, one network per arm" if KIN else "residual over the base controller",
      "| step", ck.get("step") if ck else "-", "| action filter", ema, flush=True)


def det(tag):
    net = make_actor(KIN_DIM, ck["nets"][tag]["l1.weight"].shape[0])  # the width is whatever the checkpoint was trained with
    net.load_state_dict(ck["nets"][tag])
    net.eval()

    def f(o):
        with torch.no_grad():
            mu, _ = net(torch.tensor(o, dtype=torch.float32).reshape(1, -1))
        return torch.tanh(mu).squeeze(0).numpy()

    return f


if KIN:
    base = base_from_obs                                   # the controller's target, moved into reach
    mlp = {"right": det("right"), "left": det("left")} if ck is not None else         {"right": base, "left": base}
else:
    net = make_actor(13)
    if ck is not None:
        net.load_state_dict(ck["sac"]["actor"])
        net.eval()

    def mlp_one(o):
        with torch.no_grad():
            mu, _ = net(torch.tensor(o, dtype=torch.float32).reshape(1, -1))
        return torch.tanh(mu).squeeze(0).numpy()

    def base(o):
        return np.zeros(ACT_DIM, dtype=np.float64)

    mlp = {"right": mlp_one, "left": mlp_one}

use_net = {"both": ("right", "left"), "right": ("right",), "left": ("left",)}.get(side, ("right", "left"))
policy = {tag: mlp[tag] if tag in use_net else base for tag in ("right", "left")}
print("network on:", use_net, "| hand-written controller on:", [t for t in ("right", "left") if t not in use_net],
      flush=True)


def look_at(eye, target):
    eye, target = np.asarray(eye, dtype=float), np.asarray(target, dtype=float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    left = np.cross([0.0, 0.0, 1.0], fwd)
    left /= np.linalg.norm(left)
    mat = np.eye(4)
    mat[:3, :3] = np.stack([fwd, left, np.cross(fwd, left)], axis=1)
    mat[:3, 3] = eye
    return sapien.Pose(mat)


def find_font(size):
    cands = []
    try:
        import matplotlib
        cands.append(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf/DejaVuSans-Bold.ttf"))
    except Exception:
        pass
    cands += ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for c in cands:
        if os.path.exists(c):
            return ImageFont.truetype(c, size)
    print("no TrueType font found: falling back to the default bitmap font", flush=True)
    return ImageFont.load_default()


FONT, SMALL = find_font(26), find_font(22)
NOTE = "SAPIEN physics   |   red mallet: right arm   blue mallet: left arm   |   0.5x speed"


def caption(img, left_text, right_text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    d.rectangle([0, 0, W, 46], fill=(12, 16, 22, 200))
    # two lines on the left so a long title never runs into the rally counter
    d.text((16, 3), left_text, font=SMALL, fill=(240, 240, 240))
    d.text((16, 25), NOTE, font=find_font(16), fill=(176, 184, 196))
    d.text((W - 16 - d.textlength(right_text, font=SMALL), 11), right_text, font=SMALL, fill=(255, 214, 120))
    return np.asarray(im)


def card(lines, seconds=2.0):
    im = Image.new("RGB", (W, H), (18, 22, 30))
    d = ImageDraw.Draw(im)
    y = H // 2 - 34 * len(lines)
    for i, line in enumerate(lines):
        font = FONT if i == 0 else SMALL
        color = (255, 255, 255) if i == 0 else (200, 206, 216)
        d.text(((W - d.textlength(line, font=font)) / 2, y), line, font=font, fill=color)
        y += 64 if i == 0 else 44
    return np.asarray(im)


env = DuelGymSP(seed=seed0, ema_alpha=ema, obs_mode="kin" if KIN else "with_ref",
                action_mode="absolute" if KIN else "residual")

# ---- 1. selection pass (no rendering)
cands = []
t0 = time.time()
for k in range(n_try):
    env.reset(seed0 + k)
    _, _, info = env.collect(policy, record=False)
    cands.append((info["returns"] + (10 if info["winner"] else 0), seed0 + k, info))
    print("select seed %d: returns=%2d right=%2d left=%2d winner=%s end=%s failed_side=%s actions=%d" % (
        seed0 + k, info["returns"], info["right_returns"], info["left_returns"], info["winner"], info["end"],
        info["failed_side"], info["actions"]), flush=True)
cands.sort(key=lambda c: (-c[0], c[1]))
picked = cands[:n_pick]
rets = np.array([c[2]["returns"] for c in cands], dtype=float)
print("selection over %d seeds: avg returns %.2f, median %.1f, max %d, goals %d (%.0f s)" % (
    n_try, rets.mean(), np.median(rets), rets.max(), sum(1 for c in cands if c[2]["winner"]), time.time() - t0),
    flush=True)
print("picked seeds:", [c[1] for c in picked], flush=True)

# ---- 2. replay with the camera, frames go straight into the encoder
writer = imageio.get_writer(out_path, fps=FPS, codec="libx264", quality=8, macro_block_size=1)
intro = card([title, "trained against the base controller, then used on both arms",
              "SAPIEN physics, 250 Hz   |   red mallet: right arm   blue mallet: left arm",
              "0.5x speed   |   rally %d of %d, the %d longest" % (n_pick, n_try, n_pick)])
for _ in range(int(2.0 * FPS)):
    writer.append_data(intro)
total, t_all = 0, time.time()
for rank, (_, seed, _) in enumerate(picked):
    env.reset(seed)
    task = env.task
    cam = task.scene.add_camera("video", W, H, FOVY, 0.1, 100)
    cam.entity.set_pose(look_at(EYE, TARGET))
    st = {"tick": 0, "n": 0, "stop": None}

    def end_hook():
        st["stop"] = st["n"] + 15          # half a second after the rally is decided

    env.end_hook = end_hook

    def frame_hook():
        if st["tick"] % TICKS_PER_FRAME:
            st["tick"] += 1
            return
        st["tick"] += 1
        if (st["stop"] is not None and st["n"] >= st["stop"]) or st["n"] >= MAX_FRAMES:
            return
        task.scene.update_render()
        cam.take_picture()
        rgba = np.asarray(cam.get_picture("Color"))
        img = (rgba[:, :, :3] * 255).clip(0, 255).astype(np.uint8)
        nhits = len(task.hits)
        n_r = sum(1 for h in task.hits if h["player"] == "right")
        writer.append_data(caption(img, title, "rally %d    right %d : %d left" % (nhits, n_r, nhits - n_r)))
        st["n"] += 1

    env.frame_hook = frame_hook
    t1 = time.time()
    _, _, info = env.collect(policy, record=False)
    env.frame_hook = env.end_hook = None
    total += st["n"]
    print("recorded seed %d: returns=%d winner=%s end=%s frames=%d (%.0f s video) in %.0f s" % (
        seed, info["returns"], info["winner"], info["end"], st["n"], st["n"] / FPS, time.time() - t1), flush=True)
    if rank + 1 < len(picked):
        nxt = card(["next rally"])
        for _ in range(int(1.0 * FPS)):
            writer.append_data(nxt)
writer.close()
print("VIDEO_DONE %s frames=%d bytes=%d wall=%.0fs" % (out_path, total, os.path.getsize(out_path),
                                                       time.time() - t_all), flush=True)
