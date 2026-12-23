#!/usr/bin/env python
"""Rally-persistence diagnostic.

The user's point: a duel is not about scoring, it is about *returning* the puck
no matter how many times it bounced, as long as it stays inside the reachable
box.  So for every single-arm episode we want to know:

  * how far into the far half the puck travelled (i.e. did it actually leave us)
  * how many times it came back into our reachable band afterwards
  * how many of those chances we took (contact) vs wasted

Reads the rollout json written by pi05_rollout_single.py:
    traj[:] = [frame, px, py, vx, vy, mpx, mpy, mpz, mvx, mvy, mvz, u]
"""
import glob
import json
import sys

import numpy as np

# reachable band of the near (right) arm, measured empirically from contacts
NEAR_BAND = (-0.60, 0.25)     # puck y we can physically get to
FAR_WALL = 1.85               # beyond this the puck is gone to the far end
WALL_X = 0.70


def load(path):
    rows = []
    for f in sorted(glob.glob(path + "/seed_*.json")):
        try:
            with open(f) as fh:
                rows.append(json.load(fh))
        except Exception:
            pass
    return rows


def bounces(t):
    """Count wall reflections using velocity sign flips near the walls."""
    n = 0
    for i in range(1, len(t)):
        px, py = t[i - 1, 1], t[i - 1, 2]
        vx0, vy0 = t[i - 1, 3], t[i - 1, 4]
        vx1, vy1 = t[i, 3], t[i, 4]
        if abs(px) > WALL_X - 0.06 and vx0 * vx1 < 0:
            n += 1
        if (py > FAR_WALL - 0.12 or py < NEAR_BAND[0] + 0.04) and vy0 * vy1 < 0:
            n += 1
    return n


def analyse(tag):
    rows = load(tag)
    if not rows:
        print("%-18s no data" % tag.split("/")[-1])
        return
    seeds = len(rows)
    contact = sum(1 for r in rows if r.get("contact"))
    scored = sum(1 for r in rows if r.get("scored"))

    chances = 0          # times the puck entered the reachable band
    taken = 0            # those that ended in a contact
    second_chance = 0    # episodes where the puck came back after leaving
    second_taken = 0
    bnc = []
    dwell = []
    reach_y = []

    for r in rows:
        t = np.asarray(r["traj"], float)
        if len(t) < 3:
            continue
        bnc.append(bounces(t))
        py = t[:, 2]
        # in-band intervals: how long the puck spends where we could hit it
        inband = (py > NEAR_BAND[0]) & (py < NEAR_BAND[1])
        dwell.append(float(inband.mean()))

        # count separate visits to the band (each contiguous run = 1 chance)
        runs = 0
        prev = False
        for v in inband:
            if v and not prev:
                runs += 1
            prev = v
        chances += runs

        # did it come back after a first departure?
        left_at = None
        for i, v in enumerate(py):
            if v > NEAR_BAND[1] + 0.15:
                left_at = i
                break
        if left_at is not None and (py[left_at:] < NEAR_BAND[1]).any():
            second_chance += 1

        # actual contact frame -> puck y there (empirical reach limit)
        cf = r.get("contact_frame")
        if cf is not None:
            idx = np.where(t[:, 0].astype(int) == int(cf))[0]
            if len(idx):
                reach_y.append(float(t[idx[0], 2]))
                taken += 1

    print("%-16s seeds %2d | contact %2d scored %2d" %
          (tag.split("/")[-1], seeds, contact, scored))
    print("   band visits %d | contacts %d | episodes with a 2nd chance %d | "
          "in-band dwell %.2f | bounces med %.0f max %.0f"
          % (chances, taken, second_chance, np.median(dwell),
             np.median(bnc), max(bnc) if bnc else 0))
    if reach_y:
        print("   puck y at contact: min %.2f med %.2f max %.2f"
              % (min(reach_y), np.median(reach_y), max(reach_y)))
    print()


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        analyse(tag)
