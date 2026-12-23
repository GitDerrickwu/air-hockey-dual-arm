"""Compare c_off / c_live / c_frz: what changes at the contact frame."""
import glob
import json
import math
import sys

TAGS = sys.argv[1:] or ["c_off", "c_live", "c_frz"]
ROOT = "/dev/shm/fw/rollout"

for tag in TAGS:
    print("== " + tag)
    rows = []
    for p in sorted(glob.glob("%s/%s/seed_*.json" % (ROOT, tag))):
        d = json.load(open(p))
        t = d["traj"]
        cf = d["contact_frame"]
        rec = dict(seed=d["seed"], contact=d["contact"], scored=d["scored"],
                   conceded=d["conceded"], cf=cf, end=t[-1][1:3])
        if cf is not None:
            i = min(cf, len(t) - 1)
            r = t[i]
            rec["mz"] = r[7]
            rec["mvy"] = r[9]
            rec["mx"] = r[5]
            rec["px"] = r[1]
            rec["u"] = r[11] if len(r) > 11 else 0.0
            post = [q for q in t if q[0] >= cf]
            sp = [math.hypot(q[3], q[4]) for q in post]
            k = sp.index(max(sp))
            rec["vout"] = max(sp)
            rec["ang"] = math.degrees(math.atan2(post[k][3], post[k][4]))
        rows.append(rec)
        print("  %d c=%-5s s=%-5s cf=%-4s mz=%s mvy=%s vout=%s ang=%s end=(%+.2f,%+.2f)"
              % (rec["seed"], rec["contact"], rec["scored"], rec["cf"],
                 ("%.3f" % rec["mz"]) if "mz" in rec else "  -  ",
                 ("%+.2f" % rec["mvy"]) if "mvy" in rec else "  -  ",
                 ("%.2f" % rec["vout"]) if "vout" in rec else " - ",
                 ("%+.0f" % rec["ang"]) if "ang" in rec else " - ",
                 rec["end"][0], rec["end"][1]))
    n = len(rows)
    hit = [r for r in rows if r["contact"]]
    print("  --- contact %d/%d scored %d/%d conceded %d/%d"
          % (len(hit), n, sum(r["scored"] for r in rows), n,
             sum(r["conceded"] for r in rows), n))
    if hit:
        mz = sorted(r["mz"] for r in hit)
        mv = sorted(abs(r["mvy"]) for r in hit)
        vo = sorted(r["vout"] for r in hit)
        print("  --- |mvy| median %.2f p10 %.2f | mz median %.4f (min %.4f max %.4f) | vout median %.2f"
              % (mv[len(mv) // 2], mv[int(0.1 * (len(mv) - 1))], mz[len(mz) // 2], mz[0], mz[-1],
                 vo[len(vo) // 2]))
