#!/usr/bin/env python3
"""Pick one demonstrable example of each incoming-ball type from the collected
demonstrations, using physics checks on the recovered puck trajectory.

Camera note: the observation camera covers y in [-0.50, 0.62] (our half plus
12 cm past the centre line, 4.64 mm/px).  Consequences:
  * side-board and near-end-board bounces are fully visible;
  * a far-board bounce happens off-screen -- only the ball coming back into
    view can be shown, which is identified by the wall signature
    (vy reverses, |vy_ret|/|vy_out| ~ 0.4-0.9, round trip 1.2-2.5 s);
  * a dead-ball re-serve also starts off-screen, so it is shown as
    "puck stalls, then a fresh serve arrives".

Each clip draws the recent trajectory of the puck so the path is readable.
"""
import glob
import json
import os
import sys

import imageio.v2 as iio
import numpy as np
from scipy import ndimage

SRC = "/dev/shm/fw/top_200"
OUT = "/dev/shm/fw/cases2"
KX, BX = 0.00464, -0.555
KY, BY = -0.00466, 0.619
FPS = 25.0
DT = 1.0 / FPS


def blob_candidates(img, ox=0, oy=0):
    g = img.mean(axis=2)
    sat = img.max(axis=2).astype(np.int16) - img.min(axis=2).astype(np.int16)
    mask = (g < 75) & (sat < 30)
    lab, n = ndimage.label(mask)
    out = []
    if n == 0:
        return out
    objs = ndimage.find_objects(lab)
    areas = ndimage.sum(mask, lab, range(1, n + 1))
    for i, sl in enumerate(objs):
        a = float(areas[i])
        if not (85 <= a <= 200):
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if not (0.75 <= w / max(h, 1) <= 1.30):
            continue
        if a / float(h * w) < 0.62:
            continue
        ys, xs = np.where(lab[sl] == i + 1)
        out.append((ox + sl[1].start + xs.mean(), oy + sl[0].start + ys.mean(), a))
    return out


def track(frames):
    n = len(frames)
    px = np.full((n, 2), np.nan)
    seen = np.zeros(n, bool)
    last = None
    vel = np.zeros(2)
    for i, fr in enumerate(frames):
        if last is None:
            cands = blob_candidates(fr)
        else:
            pred = last + vel
            cx, cy = int(pred[0]), int(pred[1])
            r = 34
            x0, x1 = max(cx - r, 0), min(cx + r, 240)
            y0, y1 = max(cy - r, 0), min(cy + r, 240)
            cands = (blob_candidates(fr[y0:y1, x0:x1], x0, y0)
                     if x1 > x0 and y1 > y0 else blob_candidates(fr))
        if not cands:
            if last is not None:
                last = last + vel          # keep the local window alive
                vel *= 0.75
            continue
        if last is None:
            pick = min(cands, key=lambda c: abs(c[1] - 30))   # fresh serve: top
        else:
            pred = last + vel
            pick = min(cands, key=lambda c: (c[0] - pred[0]) ** 2 + (c[1] - pred[1]) ** 2)
            if (pick[0] - pred[0]) ** 2 + (pick[1] - pred[1]) ** 2 > 45 ** 2:
                pick = min(cands, key=lambda c: abs(c[1] - 30))
        px[i] = pick[:2]
        seen[i] = True
        if last is not None:
            vel = 0.45 * vel + 0.55 * (px[i] - last)
        last = px[i]
    xy = np.stack([KX * px[:, 0] + BX, KY * px[:, 1] + BY], axis=1)
    return xy, seen


def analyse(xy, seen):
    n = len(xy)
    good = seen.sum()
    ev = {"n": n, "seen": int(good), "frac": good / max(n, 1)}
    if good < 20:
        return ev, None
    idx = np.arange(n)
    for c in (0, 1):
        v = xy[:, c]
        m = ~np.isnan(v)
        xy[:, c] = np.interp(idx, idx[m], v[m])
    v = np.gradient(xy, DT, axis=0)
    sp = np.linalg.norm(v, axis=1)
    ev["vmax"] = float(np.max(sp))
    ev["y_max"] = float(np.max(xy[:, 1]))
    ev["y_min"] = float(np.min(xy[:, 1]))
    ev["x_max"] = float(np.max(np.abs(xy[:, 0])))

    # ---- side board: |x| near the wall, vx reverses, energy drops ----------
    for i in range(4, n - 4):
        if abs(xy[i, 0]) > 0.355 and v[i - 3, 0] * v[i + 1, 0] < 0:
            r = abs(v[i + 1, 0]) / max(abs(v[i - 3, 0]), 1e-3)
            if 0.25 < r < 0.95 and abs(v[i - 3, 0]) > 0.30:
                ev.setdefault("bank_side", i)
                ev.setdefault("bank_side_r", float(r))

    # ---- near end board: y < -0.30, vy flips - to + ------------------------
    for i in range(4, n - 4):
        # the near board face is y ~ -0.41 (puck radius 0.03); a mallet block
        # happens ~10 cm earlier, around y = -0.25..-0.31, and is not a bounce
        if xy[i, 1] < -0.37 and v[i - 3, 1] < -0.35 and v[i + 1, 1] > 0.10:
            r = abs(v[i + 1, 1]) / max(abs(v[i - 3, 1]), 1e-3)
            if 0.25 < r < 0.80 and abs(xy[i, 0]) < 0.34:
                ev.setdefault("bank_near", i)
                ev.setdefault("bank_near_r", float(r))

    # ---- far board round trip: leaves top edge, returns later downwards ----
    for i in range(2, n - 30):
        if seen[i] and xy[i, 1] > 0.50 and v[i, 1] > 0.25:
            vout = v[i, 1]
            for j in range(i + 25, min(i + 70, n)):
                if seen[j] and xy[j, 1] < 0.45 and v[j, 1] < -0.15:
                    r = abs(v[j, 1]) / max(abs(vout), 1e-3)
                    if 0.30 < r < 0.95:
                        ev.setdefault("far_return", i)
                        ev.setdefault("far_return_r", float(r))
                        ev.setdefault("far_return_dt", float((j - i) * DT))
                        ev.setdefault("far_return_in", j)
                        ev["far_return_clip"] = j  # the part that is on camera
                    break

    # ---- dead ball: sustained near-stationary puck, then a fresh serve -----
    for i in range(10, n - 20):
        w = sp[i - 10:i]
        if np.median(w) < 0.10 and seen[i - 10:i].mean() > 0.8:
            run = 0
            k = i
            while k < n and sp[k] < 0.12:
                run += 1
                k += 1
            if run >= 27 and k < n - 10:      # >=1.1 s stopped
                for j in range(k, min(k + 12, n)):
                    if seen[j] and xy[j, 1] > 0.40 and v[j, 1] < -0.15:
                        ev.setdefault("dead_slow", i)
                        ev.setdefault("dead_serve", j)
                        break
                if "dead_slow" in ev:
                    break

    # ---- straight incoming: no lateral drift, no bounce -------------------
    k = min(28, n)
    if k > 10 and seen[:k].mean() > 0.8:
        seg = xy[:6]
        dv = np.polyfit(np.arange(k), xy[:k, 1], 1)[0]
        if dv < -0.005 and np.ptp(xy[:k, 0]) < 0.05 and xy[:k, 1].min() > -0.10:
            ev["straight"] = 3
    return ev, v


def draw_trail(frames, xy, i0, i1, trail=26):
    px = np.stack([(xy[:, 0] - BX) / KX, (xy[:, 1] - BY) / KY], axis=1)
    out = []
    for i in range(i0, i1):
        f = frames[i].copy()
        for k in range(max(trail - 20, 0), trail + 1):
            j = i - trail + k
            if j < 0 or j >= len(px) or not np.all(np.isfinite(px[j])):
                continue
            cx, cy = int(px[j, 0]), int(px[j, 1])
            if 1 <= cx <= 238 and 1 <= cy <= 238:
                f[cy - 1:cy + 1, cx - 1:cx + 1] = (0, 235, 255)
        if np.all(np.isfinite(px[i])):
            cx, cy = int(round(px[i, 0])), int(round(px[i, 1]))
            yy, xx = np.ogrid[-13:14, -13:14]
            ring = (xx * xx + yy * yy <= 169) & (xx * xx + yy * yy >= 121)
            y0, y1 = max(cy - 13, 0), min(cy + 14, 240)
            x0, x1 = max(cx - 13, 0), min(cx + 14, 240)
            if y1 > y0 and x1 > x0:
                sub = ring[(y0 - (cy - 13)):(y1 - (cy - 13)), (x0 - (cx - 13)):(x1 - (cx - 13))]
                patch = f[y0:y1, x0:x1]
                patch[sub] = (0, 235, 255)
        out.append(np.repeat(np.repeat(f, 2, axis=0), 2, axis=1))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC, "seed_*.npz")))
    base = 2
    traj = {}
    rows = []
    for k, f in enumerate(files):
        d = np.load(f)
        frames = d["image"][:, 1]
        xy, seen = track(frames)
        ev, _ = analyse(xy, seen)
        ev["seed"] = int(d["seed"])
        ev["file"] = os.path.basename(f)
        ev["episode"] = base + k
        rows.append(ev)
        traj[int(d["seed"])] = xy.astype(np.float32)
        if (k + 1) % 25 == 0:
            print("scanned %d/%d" % (k + 1, len(files)), flush=True)
    json.dump(rows, open(os.path.join(OUT, "events.json"), "w"), indent=1)

    keys = ["bank_side", "bank_near", "far_return", "slow_drift", "straight", "dead_slow"]
    summary = {}
    for key in keys:
        c = [r for r in rows if key in r]
        c.sort(key=lambda r: (-r["frac"], r["n"]))
        summary[key] = c[:5]
        print("%-11s %3d hits  best %s" % (key, len(c),
              ["%d@%d" % (r["seed"], r[key]) for r in c[:3]]), flush=True)

    # slow drift (speed based, separate pass)
    win = 25
    slow = []
    win = 75                                  # 3 s
    for r in rows:
        xy = traj[r["seed"]]
        n = len(xy)
        if n < win + 10 or r["frac"] < 0.9:
            continue
        sp = np.linalg.norm(np.gradient(xy, DT, axis=0), axis=1)
        for i in range(0, n - win):
            w = sp[i:i + win]
            d = np.linalg.norm(xy[i + win - 1] - xy[i])
            if 0.08 < np.median(w) < 0.30 and 0.30 < d < 1.20 \
               and np.median(xy[i:i + win, 1]) < 0.45:
                slow.append(dict(seed=r["seed"], episode=r["episode"], n=n,
                                 frac=r["frac"], slow_drift=i, drift=d,
                                 vmed=float(np.median(w))))
                break
    slow.sort(key=lambda r: (-r["frac"], r["n"]))
    summary["slow_drift"] = slow[:5]
    print("slow_drift   %d hits  best %s" % (len(slow),
          ["%d@%d" % (r["seed"], r["slow_drift"]) for r in slow[:3]]), flush=True)

    windows = {
        "bank_side": (-30, 55),
        "bank_near": (-30, 55),
        "far_return": (-40, 45),
        "slow_drift": (-10, 100),
        "straight": (0, 55),
        "dead_slow": (-30, 80),
    }
    for key in windows:
        cands = summary.get(key) or []
        if not cands:
            continue
        c = cands[0]
        d = np.load(os.path.join(SRC, os.path.basename(
            files[c["seed"] - 1] if False else "%s" % "seed_%d.npz" % c["seed"])))
        frames = d["image"][:, 1]
        xy = traj[c["seed"]].astype(np.float64)
        a, b = windows[key]
        f0 = c.get(key + "_clip", c.get(key, 0))
        i0, i1 = max(0, f0 + a), min(len(frames), f0 + b)
        clip = draw_trail(frames, xy, i0, i1)
        p = os.path.join(OUT, "%s_seed%d.mp4" % (key, c["seed"]))
        iio.mimsave(p, clip, fps=FPS, macro_block_size=1, codec="libx264",
                    output_params=["-crf", "18", "-pix_fmt", "yuv420p"])
        print("  clip", p, len(clip), "frames", flush=True)
    json.dump({k: [{kk: vv for kk, vv in r.items() if kk != "file"} for r in v]
               for k, v in summary.items()},
              open(os.path.join(OUT, "picks.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
