#!/usr/bin/env python
"""Per-frame mallet forward speed around contact, to see whether the policy
contacts while the swing is still accelerating (soft shot) vs at its peak.

traj row: [frame, px, py, vx, vy, mpx, mpy, mpz, mvx, mvy, mvz, assist_u]
Mallet forward (toward far goal) is +y => mvy.  We report mvy over a window
around the contact frame, plus peak and where it occurs.
"""
import sys, json, glob, os
import numpy as np

MVY = 9      # mallet vy index
MVEL = (8, 9, 10)
V_IDX = (3, 4)


def analyze_dir(d, win=8):
    files = sorted(glob.glob(os.path.join(d, "seed_*.json")))
    name = os.path.basename(d.rstrip("/"))
    print("\n### %s (%d seeds)" % (name, len(files)))
    rows = []
    for f in files:
        r = json.load(open(f))
        if not r.get("contact") or r.get("contact_frame") is None or not r.get("traj"):
            continue
        t = np.asarray(r["traj"], float)
        cf = int(r["contact_frame"])
        idx = np.where(t[:, 0].astype(int) == cf)[0]
        if len(idx) == 0:
            continue
        i = int(idx[0])
        lo, hi = max(0, i - win), min(len(t), i + win + 1)
        seg = t[lo:hi]
        mvy = seg[:, MVY]
        mspeed = np.linalg.norm(seg[:, MVEL], axis=1)
        # mallet forward speed at contact frame (use frame itself and +1)
        mc = float(np.median(t[max(0, i):i + 2, MVY]))
        peak = float(np.max(mvy))
        peak_rel = int(np.argmax(mvy)) - (i - lo)   # frames relative to contact
        vout = float(np.median(t[i + 1:i + 3, 4])) if i + 3 <= len(t) else float("nan")
        vin = float(np.median(t[max(0, i - 2):i, 4]))
        rows.append(dict(seed=r.get("seed"), mc=mc, peak=peak, peak_rel=peak_rel,
                         frac=(mc / peak if peak > 1e-6 else 0), vout=vout, vin=vin,
                         mvy_seq=[round(float(x), 2) for x in mvy]))

    if not rows:
        print("  no contact data")
        return
    mcs = np.array([x["mc"] for x in rows])
    peaks = np.array([x["peak"] for x in rows])
    fracs = np.array([x["frac"] for x in rows])
    vouts = np.array([x["vout"] for x in rows])
    print("  contact mallet v_y: median %.2f (p10 %.2f p90 %.2f) m/s" %
          (np.median(mcs), np.percentile(mcs, 10), np.percentile(mcs, 90)))
    print("  peak mallet v_y in window: median %.2f" % np.median(peaks))
    print("  contact/peak ratio: median %.2f (=> contact happens at %.0f%% of peak)" %
          (np.median(fracs), 100 * np.median(fracs)))
    print("  puck |vout_y| median %.2f" % np.median(np.abs(vouts)))
    for x in sorted(rows, key=lambda z: -z["vout"])[:6]:
        print("    s%-6s mc=%.2f peak=%.2f(%+d) frac=%.2f vin=%.2f vout=%.2f | mvy=%s" %
              (x["seed"], x["mc"], x["peak"], x["peak_rel"], x["frac"],
               x["vin"], x["vout"], x["mvy_seq"]))


if __name__ == "__main__":
    for d in sys.argv[1:]:
        analyze_dir(d)
