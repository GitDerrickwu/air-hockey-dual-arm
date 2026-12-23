#!/usr/bin/env python
"""Contact diagnostics WITH physics filter (vout_y <= 1.6 and mallet vmax <= 2.5)
to avoid fake goals from re-hit / lifted-mallet shots inflating the stats.

Usage (remote, robotwin python with numpy):
    python diag_phys.py /dev/shm/fw/rollout/f5999_frz /dev/shm/fw/rollout/dag3_1000_frz ...
"""
import sys, json, glob, os
import numpy as np

V_IDX = (3, 4)       # puck vx, vy
M_IDX = (8, 9, 10)   # mallet vx, vy, vz
VOUT_CAP = 1.6
VMAX_CAP = 2.5


def infer(traj, cf, win=2):
    t = np.asarray(traj, dtype=np.float64)
    if t.ndim != 2 or t.shape[0] < 3:
        return None
    frames = t[:, 0].astype(int)
    idx = np.where(frames == int(cf))[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    pre = t[max(0, i - win):i][:, V_IDX]
    post = t[i + 1:i + 1 + win][:, V_IDX]
    if len(pre) == 0 or len(post) == 0:
        return None
    vin = np.median(pre, axis=0)
    vout = np.median(post, axis=0)
    dv = vout - vin
    nrm = float(np.linalg.norm(dv))
    if nrm < 1e-6:
        return None
    n = dv / nrm
    ny = float(n[1])
    nx = float(n[0])
    if ny < 0:
        ang = 180.0 - abs(float(np.degrees(np.arctan2(nx, abs(ny) + 1e-9))))
    else:
        ang = abs(float(np.degrees(np.arctan2(nx, ny))))
    seg = t[max(0, i - 10):i + 11][:, M_IDX]
    vmax = float(np.max(np.linalg.norm(seg, axis=1))) if len(seg) else 0.0
    return dict(ny=ny, ang=ang, vin=vin, vout=vout, vmax=vmax)


def analyze(d):
    files = sorted(glob.glob(os.path.join(d, "seed_*.json")))
    rows = []
    for f in files:
        try:
            r = json.load(open(f))
        except Exception:
            continue
        g = None
        if r.get("contact") and r.get("contact_frame") is not None and r.get("traj"):
            g = infer(r["traj"], r["contact_frame"])
        rows.append((r, g))

    contacts = [(r, g) for r, g in rows if r.get("contact")]
    scored = [(r, g) for r, g in rows if r.get("scored")]
    phys = [(r, g) for r, g in contacts
            if g is not None and abs(g["vout"][1]) <= VOUT_CAP and g["vmax"] <= VMAX_CAP]
    fake = [(r, g) for r, g in contacts
            if g is not None and (abs(g["vout"][1]) > VOUT_CAP or g["vmax"] > VMAX_CAP)]

    name = os.path.basename(d.rstrip("/"))
    def med(vals):
        return float(np.median(vals)) if vals else float("nan")
    angs = [g["ang"] for _, g in phys]
    nys = [g["ny"] for _, g in phys]
    vouts = [abs(g["vout"][1]) for _, g in phys]
    vmaxes = [g["vmax"] for _, g in phys]
    scored_phys = sum(1 for r, _ in phys if r.get("scored"))

    print("%-18s seeds %2d | contact %2d | scored %2d | phys %2d (fake %2d) scored_phys %d"
          % (name, len(rows), len(contacts), len(scored), len(phys), len(fake), scored_phys))
    if phys:
        print("%-18s n_y med %.3f | ang med %5.1f  p90 %5.1f  within10 %2d/%2d | "
              "|vout_y| med %.2f  (<0.3: %2d/%2d) | vmax med %.2f"
              % ("", med(nys), med(angs), float(np.percentile(angs, 90)),
                 sum(1 for a in angs if a <= 10), len(angs),
                 med(vouts), sum(1 for v in vouts if v < 0.3), len(vouts), med(vmaxes)))
    if fake:
        worst = sorted(fake, key=lambda x: -abs(x[1]["vout"][1]))[:3]
        print("%-18s fake shots: %s" % ("", ", ".join(
            "s%s vout=(%.1f,%.1f) vmax=%.1f" % (
                r.get("seed"), g["vout"][0], g["vout"][1], g["vmax"]) for r, g in worst)))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        analyze(d)
