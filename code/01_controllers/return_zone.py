#!/usr/bin/env python3
"""The two zones that define a legal rally exchange.

our zone  = where THIS arm can put its mallet at strike height (measured).
opp zone  = where the OTHER arm can do the same.  The two robot bases are at
            (+0.30, -0.78) and (-0.30, +1.78), i.e. point-symmetric about the
            table centre (0, 0.5), so the opponent zone is the mirror image:
                x' = -x        y' = 1.0 - y
            Cross-check: the v8 expert measured mallet reach as
            right y in [-0.48, 0.04] and left y in [0.96, 1.48] -- exactly
            what y' = 1 - y gives.

Both zones are conservative: `margin` erodes the mask so a point needs a real
patch of reachable cells around it, not a single lucky grid cell.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REACH = os.path.join(HERE, "chain_audit", "reach_v4.json")

TABLE_X = 0.5          # |x| <= 0.5 is on the table
TABLE_Y0, TABLE_Y1 = -0.5, 1.5
MIDLINE_Y = 0.0
PUCK_RADIUS = 0.03


class Zone:
    def __init__(self, path=DEFAULT_REACH):
        d = json.load(open(path))
        self.xs = np.asarray(d["grid"]["xs"], float)
        self.ys = np.asarray(d["grid"]["ys"], float)      # ascending
        self.mask = np.asarray(d["mask"], int).astype(bool)
        self.step = float(d["grid"]["step"])
        self.source = path

    # ---------------------------------------------------------------- lookup
    def index(self, x, y):
        ix = int(round((x - self.xs[0]) / self.step))
        iy = int(round((y - self.ys[0]) / self.step))
        if 0 <= ix < len(self.xs) and 0 <= iy < len(self.ys):
            return ix, iy
        return None

    def raw(self, x, y):
        k = self.index(x, y)
        return bool(k is not None and self.mask[k[1], k[0]])

    def has(self, x, y, margin=0):
        """True inside the zone; `margin` cells of erosion for a safe call."""
        k = self.index(x, y)
        if k is None:
            return False
        ix, iy = k
        for dy in range(-margin, margin + 1):
            for dx in range(-margin, margin + 1):
                jx, jy = ix + dx, iy + dy
                if not (0 <= jx < len(self.xs) and 0 <= jy < len(self.ys)):
                    return False
                if not self.mask[jy, jx]:
                    return False
        return True

    # ---------------------------------------------------------------- zones
    def our(self, x, y, margin=0):
        return self.has(x, y, margin)

    def opp(self, x, y, margin=0):
        return self.has(-x, 1.0 - y, margin)

    def on_table(self, x, y):
        return (abs(x) <= TABLE_X - PUCK_RADIUS
                and TABLE_Y0 + PUCK_RADIUS <= y <= TABLE_Y1 - PUCK_RADIUS)

    def cells(self, margin=0):
        out = []
        for iy, y in enumerate(self.ys):
            for ix, x in enumerate(self.xs):
                if self.has(x, y, margin):
                    out.append((float(x), float(y)))
        return out

    def describe(self):
        rows = []
        for iy in range(len(self.ys) - 1, -1, -1):
            xs = [self.xs[ix] for ix in range(len(self.xs)) if self.mask[iy, ix]]
            rows.append((round(float(self.ys[iy]), 3),
                         (round(float(min(xs)), 3), round(float(max(xs)), 3)) if xs else None))
        return rows


if __name__ == "__main__":
    z = Zone()
    print("source", z.source)
    print("cells", int(z.mask.sum()), "of", z.mask.size)
    print("y        x span (our)        x span (opp)")
    for y, span in z.describe():
        oy = 1.0 - y
        xs = [z.xs[i] for i in range(len(z.xs)) if z.mask[z.index(0.0, y)[1], i]]
        ospan = (round(-max(xs), 3), round(-min(xs), 3)) if xs else None
        print("%+.2f     %-18s  y'=%+.2f %s" % (y, span, oy, ospan))
    print("\nour(-0.2,-0.3)", z.our(-0.2, -0.3), " opp(0.2,1.3)", z.opp(0.2, 1.3))
