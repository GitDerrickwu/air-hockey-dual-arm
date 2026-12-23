#!/usr/bin/env python
"""From pi05_rollout_single seed_*.json, infer contact normal n = normalize(v_out - v_in)
and report how 'straight' the shot is. The cleaner the normal (n_y -> 1, side angle -> 0),
the better DAgger is fixing the 'hit-straight' problem.

Usage (remote, robotwin python which has numpy):
    python diag_normal.py /dev/shm/fw/rollout/f5999_off /dev/shm/fw/rollout/dag500_off ...
"""
import sys, json, glob, os
import numpy as np

# traj row layout (see pi05_rollout_single.py):
# [frame, px, py, vx, vy, mpx, mpy, mpz, mvx, mvy, mvz, assist_u]
V_IDX = (3, 4)


def infer_normal(traj, contact_frame, win=2):
    """Return (n_xy, v_in, v_out) inferred from velocity jump, or None."""
    traj = np.asarray(traj, dtype=np.float64)
    if traj.ndim != 2 or traj.shape[0] < 3:
        return None
    frames = traj[:, 0].astype(int)
    idx = np.where(frames == int(contact_frame))[0]
    if len(idx) == 0:
        return None
    i = int(idx[0])
    pre = traj[max(0, i - win):i][:, V_IDX]        # before contact
    post = traj[i + 1:i + 1 + win][:, V_IDX]       # after contact
    if len(pre) == 0 or len(post) == 0:
        return None
    v_in = np.median(pre, axis=0)
    v_out = np.median(post, axis=0)
    dv = v_out - v_in
    nrm = float(np.linalg.norm(dv))
    if nrm < 1e-6:
        return None
    return dv / nrm, v_in, v_out


def side_angle_deg(n):
    """Angle between inferred normal and +y (the ideal shooting direction)."""
    ny = float(n[1])
    nx = float(n[0])
    if ny < 0:  # shot went backwards
        return 180.0 - abs(np.degrees(np.arctan2(nx, abs(ny) + 1e-9)))
    return abs(float(np.degrees(np.arctan2(nx, ny))))


def analyze_dir(d):
    files = sorted(glob.glob(os.path.join(d, "seed_*.json")))
    if not files:
        print("  [no seed_*.json]")
        return
    rows = []
    for f in files:
        try:
            r = json.load(open(f))
        except Exception as e:
            print("  [skip %s: %s]" % (os.path.basename(f), e))
            continue
        seed = r.get("seed", os.path.basename(f))
        contact = bool(r.get("contact"))
        scored = bool(r.get("scored"))
        cf = r.get("contact_frame")
        rec = dict(seed=seed, contact=contact, scored=scored,
                   ny=None, ang=None, vin=None, vout=None)
        if contact and cf is not None and r.get("traj"):
            got = infer_normal(r["traj"], cf)
            if got is not None:
                n, vi, vo = got
                rec["ny"] = round(float(n[1]), 3)
                rec["ang"] = round(side_angle_deg(n), 1)
                rec["vin"] = tuple(round(float(x), 2) for x in vi)
                rec["vout"] = tuple(round(float(x), 2) for x in vo)
        rows.append(rec)

    contacts = [r for r in rows if r["contact"]]
    scored = [r for r in rows if r["scored"]]
    with_n = [r for r in contacts if r["ang"] is not None]
    angs = np.array([r["ang"] for r in with_n]) if with_n else np.array([])
    nys = np.array([r["ny"] for r in with_n]) if with_n else np.array([])

    print("\n=== %s ===" % d)
    print("  seeds %d | contact %d/%d | scored %d/%d" %
          (len(rows), len(contacts), len(rows), len(scored), len(rows)))
    if len(angs):
        print("  inferred normal: n with data %d/%d | n_y median %.3f | "
              "side angle median %.1f deg  p90 %.1f deg | within 10deg %d/%d" %
              (len(angs), len(contacts), float(np.median(nys)),
               float(np.median(angs)), float(np.percentile(angs, 90)),
               int(np.sum(angs <= 10)), len(angs)))
    # show scored seeds and their angles first, then worst offenders
    def line(r):
        return ("    seed %-7s c=%d g=%d  n_y=%-6s ang=%-6s vin=%-14s vout=%s" %
                (r["seed"], int(r["contact"]), int(r["scored"]),
                 str(r["ny"]), str(r["ang"]), str(r["vin"]), str(r["vout"])))
    print("  -- scored seeds --")
    for r in rows:
        if r["scored"]:
            print(line(r))
    print("  -- contacted seeds (sorted worst side angle) --")
    for r in sorted(with_n, key=lambda x: -x["ang"]):
        print(line(r))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for d in sys.argv[1:]:
        analyze_dir(d)
