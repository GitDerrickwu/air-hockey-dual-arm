#!/usr/bin/env python3
"""Pick one clean demonstration of each incoming-ball type from the collected set.

The puck's table position is recovered from the top camera by thresholding the
dark, unsaturated disc and mapping pixels through the calibration
(x = 0.00464*px - 0.555, y = -0.00466*py + 0.619, residual 2.7 mm).

Classes:
  bank_side    puck hits a side board (|x| ~ 0.42) and turns back in
  bank_far     puck hits the far end board (y ~ 1.44) and turns back
  slow_drift   sustained slow motion (<0.30 m/s for >=1 s)
  straight     incoming leg with no bounce before reaching us
  dead_reset   puck died in the dead band and was re-served (position jump)

Writes per-class mp4 clips (puck circled) plus a JSON report.
"""
import glob
import json
import os

import imageio.v2 as iio
import numpy as np
from scipy import ndimage

SRC = "/dev/shm/fw/top_200"
OUT = "/dev/shm/fw/cases_data"
KX, BX = 0.00464, -0.555
KY, BY = -0.00466, 0.619
FPS = 25.0
DT = 1.0 / FPS
WALL_X, FAR_Y = 0.42, 1.44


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
    """Return (n,2) array of table coords, NaN where the puck is hidden."""
    n = len(frames)
    px = np.full((n, 2), np.nan)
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
            last = None if last is None else last + vel
            vel *= 0.6
            continue
        if last is None:
            # puck is served around y ~ 1.2, i.e. upper part of the image
            best = min(cands, key=lambda c: abs(c[1] - 40))
            pick = best
        else:
            pred = last + vel
            pick = min(cands, key=lambda c: (c[0] - pred[0]) ** 2 + (c[1] - pred[1]) ** 2)
            if (pick[0] - pred[0]) ** 2 + (pick[1] - pred[1]) ** 2 > 45 ** 2:
                pick = min(cands, key=lambda c: abs(c[1] - 40))
        px[i] = (pick[0], pick[1])
        if last is not None:
            vel = 0.5 * vel + 0.5 * (px[i] - last)
        last = px[i]
    xy = np.stack([KX * px[:, 0] + BX, KY * px[:, 1] + BY], axis=1)
    # fill short gaps
    for c in (0, 1):
        v = xy[:, c]
        good = ~np.isnan(v)
        if good.sum() < 5:
            continue
        idx = np.arange(n)
        xy[:, c] = np.interp(idx, idx[good], v[good])
    return xy


def analyse(xy):
    n = len(xy)
    v = np.gradient(xy, DT, axis=0)
    sp = np.linalg.norm(v, axis=1)
    ev = {}

    # position jumps = dead-ball re-serve
    jump = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    j = [i + 1 for i in range(n - 1) if jump[i] > 0.25]
    if j:
        ev["dead_reset"] = j[0]

    # side board bounce: |x| large and vx flips
    for i in range(3, n - 3):
        if abs(xy[i, 0]) > WALL_X - 0.075 and v[i, 0] * v[i - 2, 0] < 0:
            ev.setdefault("bank_side", i)
            ev.setdefault("bank_side_x", float(xy[i, 0]))
    # far board bounce: y large and vy flips from + to -
    for i in range(3, n - 3):
        if xy[i, 1] > FAR_Y - 0.10 and v[i - 2, 1] > 0.15 and v[i, 1] < -0.05:
            ev.setdefault("bank_far", i)
            ev.setdefault("bank_far_y", float(xy[i, 1]))

    # slow drift: 1 s window with median speed < 0.30 m/s
    win = int(FPS)
    for i in range(0, n - win):
        w = sp[i:i + win]
        if np.median(w) < 0.30 and np.ptp(xy[i:i + win, 0]) + np.ptp(xy[i:i + win, 1]) > 0.10:
            ev.setdefault("slow_drift", i)
            break

    # straight incoming: first 30 frames, moving toward us, lateral travel small
    k = min(30, n)
    if k > 8:
        seg = xy[:k]
        if np.polyfit(np.arange(k), seg[:, 1], 1)[0] < -0.004 and (np.ptp(seg[:, 0]) < 0.07):
            ev["straight"] = 0

    ev["n"] = n
    ev["vmax"] = float(np.nanmax(sp))
    ev["smin"] = float(np.nanmin(sp))
    return ev, v, sp


def circle(frame, xy_px, r=14):
    img = frame.copy()
    if not np.all(np.isfinite(xy_px)):
        return img
    cx, cy = int(round(xy_px[0])), int(round(xy_px[1]))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    ring = (xx * xx + yy * yy <= r * r) & (xx * xx + yy * yy >= (r - 2) ** 2)
    y0, y1 = max(cy - r, 0), min(cy + r + 1, img.shape[0])
    x0, x1 = max(cx - r, 0), min(cx + r + 1, img.shape[1])
    if y1 <= y0 or x1 <= x0:
        return img
    sub = ring[(y0 - (cy - r)):(y1 - (cy - r)), (x0 - (cx - r)):(x1 - (cx - r))]
    patch = img[y0:y1, x0:x1]
    patch[sub] = (0, 255, 255)
    # centre dot keeps the puck identifiable when the ring is clipped
    patch[(cy - y0) - 1:(cy - y0) + 2, (cx - x0) - 1:(cx - x0) + 2] = (0, 255, 255)
    return img


def save_clip(path, frames, xy, i0, i1, scale=2):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    i0 = max(0, i0)
    i1 = min(len(frames), i1)
    px = np.stack([(xy[:, 0] - BX) / KX, (xy[:, 1] - BY) / KY], axis=1)
    out = []
    for i in range(i0, i1):
        f = circle(frames[i], px[i])
        f = np.repeat(np.repeat(f, scale, axis=0), scale, axis=1)
        out.append(f)
    iio.mimsave(path, out, fps=FPS, macro_block_size=1, codec="libx264",
                output_params=["-crf", "18", "-pix_fmt", "yuv420p"])
    return i1 - i0


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC, "seed_*.npz")))
    rows = []
    for k, f in enumerate(files):
        d = np.load(f)
        frames = d["image"][:, 1]
        xy = track(frames)
        ev, v, sp = analyse(xy)
        ev["seed"] = int(d["seed"])
        ev["file"] = os.path.basename(f)
        ev["episode"] = 2 + k
        rows.append(ev)
        if (k + 1) % 25 == 0:
            print("scanned %d/%d" % (k + 1, len(files)), flush=True)
    with open(os.path.join(OUT, "traj_events.json"), "w") as fi:
        json.dump(rows, fi, indent=1)

    def pick(key, prefer_clean=True, **kw):
        c = [r for r in rows if key in r]
        if prefer_clean:
            c.sort(key=lambda r: (len([q for q in r if q.startswith("bank") or q == "dead_reset"]), r["n"]))
        return c[:6]

    report = {}
    windows = {
        "bank_side": (-22, 55),
        "bank_far": (-22, 55),
        "slow_drift": (0, 100),
        "straight": (0, 60),
        "dead_reset": (-20, 70),
    }
    for cat in ("bank_side", "bank_far", "slow_drift", "straight", "dead_reset"):
        cands = pick(cat)
        report[cat] = [{"seed": c["seed"], "episode": c["episode"], "frame": c[cat],
                        "n": c["n"]} for c in cands]
        print(cat, [("%d@%d" % (c["seed"], c[cat])) for c in cands], flush=True)
        if not cands:
            continue
        c = cands[0]
        d = np.load(os.path.join(SRC, c["file"]))
        frames = d["image"][:, 1]
        xy = track(frames)
        a, b = windows[cat]
        i0 = max(0, c[cat] + a)
        i1 = min(len(frames), c[cat] + b)
        out = os.path.join(OUT, "%s_seed%d.mp4" % (cat, c["seed"]))
        nfr = save_clip(out, frames, xy, i0, i1)
        print("  saved", out, nfr, "frames", flush=True)
    with open(os.path.join(OUT, "picks.json"), "w") as fi:
        json.dump(report, fi, indent=1)


if __name__ == "__main__":
    main()
