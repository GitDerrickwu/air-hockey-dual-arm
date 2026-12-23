#!/usr/bin/env python3
"""Summarize one evaluation directory (seed_*.json from pi05_rollout_single)."""
import glob
import json
import sys

d = sys.argv[1]
step = sys.argv[2] if len(sys.argv) > 2 else "?"
rows = []
for f in sorted(glob.glob(d + "/seed_*.json")):
    try:
        rows.append(json.load(open(f)))
    except Exception as e:
        print("bad json", f, e)
if not rows:
    print("step %s: no results in %s" % (step, d))
    sys.exit(0)

n = len(rows)
c = sum(1 for r in rows if r.get("contact"))
s = sum(1 for r in rows if r.get("scored"))
cd = sum(1 for r in rows if r.get("conceded"))
frames = [r.get("contact_frame") for r in rows if r.get("contact")]
vout = []
for r in rows:
    tr = r.get("traj") or []
    cf = r.get("contact_frame")
    if cf is None:
        continue
    after = [t for t in tr if t[0] > cf][:4]
    if after:
        vout.append(max(abs(t[4]) for t in after))
vout.sort()


def med(v):
    return v[len(v) // 2] if v else float("nan")


print("step %4s | contact %2d/%d | scored %d | conceded %d | ct_frame med %s | "
      "|vy| after med %.2f m/s" % (step, c, n, s, cd,
                                   med([x for x in frames if x is not None]),
                                   med(vout)))
