#!/usr/bin/env python3
"""calib_topcam.py -- verify the bird's-eye observation camera.

Puts the puck at a grid of KNOWN table coordinates, renders the frame the policy
will actually see, measures the puck's pixel centroid, and fits

    x_table = a * px + b        y_table = c * py + d

Reporting the residual answers the question that matters: is the pixel->table
map a fixed linear one (so "where is the puck" is a solved problem), or does it
drift with depth the way the oblique camera did?
"""
import os
import sys
import json
import math

OUR_ARGV = list(sys.argv)          # the controller module parses sys.argv at import
sys.argv = ["calib_topcam.py", "1"]
sys.path.insert(0, "/data1/<USER>")
import numpy as np
import sapien
import duel_v9_mpc as V9
sys.argv = OUR_ARGV

TOP_CAM_POS = np.array([0.0, 0.00, 2.064])
TOP_CAM_TGT = np.array([0.0, 0.06, 0.74])
TOP_CAM_FOVY = 0.80
W, H = 240, 240

XS = [-0.42, -0.28, -0.14, 0.0, 0.14, 0.28, 0.42]
YS = [-0.46, -0.36, -0.26, -0.16, -0.06, 0.10, 0.30, 0.50]


def add_cam(task):
    cam = task.scene.add_camera("calib_cam", W, H, TOP_CAM_FOVY, 0.05, 20.0)
    fwd = TOP_CAM_TGT - TOP_CAM_POS
    fwd /= np.linalg.norm(fwd)
    lft = np.cross(np.array([0.0, 0.0, 1.0]), fwd)
    lft /= np.linalg.norm(lft)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = fwd, lft, np.cross(fwd, lft), TOP_CAM_POS
    cam.entity.set_pose(sapien.Pose(m))
    return cam


def frame(task, cam):
    task.scene.update_render()
    cam.take_picture()
    return (np.clip(cam.get_picture("Color")[..., :3], 0.0, 1.0) * 255).astype(np.uint8)


def dark_blobs(img, thr=70, min_area=100, max_area=185):
    """Connected components of dark pixels; the puck is ~130 px at this scale."""
    m = img.max(axis=2) < thr
    lab = np.zeros(m.shape, np.int32)
    cur = 0
    out = []
    hh, ww = m.shape
    for y0 in range(hh):
        row = np.nonzero(m[y0] & (lab[y0] == 0))[0]
        for x0 in row:
            if lab[y0, x0]:
                continue
            cur += 1
            stack = [(y0, x0)]
            lab[y0, x0] = cur
            ys, xs = [], []
            while stack:
                y, x = stack.pop()
                ys.append(y)
                xs.append(x)
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < hh and 0 <= nx < ww and m[ny, nx] and lab[ny, nx] == 0:
                        lab[ny, nx] = cur
                        stack.append((ny, nx))
            if min_area <= len(xs) <= max_area:
                ys = np.array(ys)
                xs = np.array(xs)
                bw = xs.max() - xs.min() + 1
                bh = ys.max() - ys.min() + 1
                if 0.80 <= bw / max(bh, 1) <= 1.25:
                    out.append({"cx": float(xs.mean()), "cy": float(ys.mean()),
                                "area": int(len(xs)), "bw": int(bw), "bh": int(bh)})
    return out


def main():
    out_dir = "/dev/shm/fw/calib_top"
    for i, a in enumerate(OUR_ARGV):
        if a == "--out" and i + 1 < len(OUR_ARGV):
            out_dir = OUR_ARGV[i + 1]
    os.makedirs(out_dir, exist_ok=True)

    task = V9.build_duel(75001)
    cam = add_cam(task)

    # park the arm out of the way: the mallet is dark too, so keep it at home and
    # ignore anything whose blob is bigger than a puck (the mallet is ~4x wider).
    q = np.array([-1.323, 0.347, -1.561, -0.338, -1.571, 0.248], np.float32)
    for _ in range(240):
        task.robot.set_arm_joints(q, np.zeros(6, np.float32), "right")
        task._step()

    z = float(task.surface_z + task.PUCK_HALF_HEIGHT + 0.0005)
    rows = []
    det = []
    for y in YS:
        for x in XS:
            task.puck_physics.set_pose(sapien.Pose(np.array([x, y, z], np.float32),
                                                   np.array([1.0, 0.0, 0.0, 0.0], np.float32)))
            task.puck_physics.set_linear_velocity(np.zeros(3, np.float32))
            for _ in range(2):
                task._step()
            img = frame(task, cam)
            blobs = dark_blobs(img)
            if not blobs:
                det.append({"x": x, "y": y, "px": None, "py": None})
                continue
            # nearest blob to the frame centre band wins (the puck is the only
            # puck-sized dark disc that moves with the target)
            b = min(blobs, key=lambda b: abs(b["area"] - 132))
            det.append({"x": x, "y": y, "px": b["cx"], "py": b["cy"],
                        "area": b["area"], "bw": b["bw"], "bh": b["bh"]})
            rows.append((x, y, b["cx"], b["cy"]))

    a = np.array(rows, float)
    report = {"n_points": len(rows), "camera": {"pos": TOP_CAM_POS.tolist(),
                                                "tgt": TOP_CAM_TGT.tolist(),
                                                "fovy": TOP_CAM_FOVY, "wh": [W, H]}}
    if len(a) >= 4:
        # x depends only on px, y only on py (a straight-down view has no cross terms)
        ax, bx = np.polyfit(a[:, 2], a[:, 0], 1)
        ay, by = np.polyfit(a[:, 3], a[:, 1], 1)
        rx = a[:, 0] - (ax * a[:, 2] + bx)
        ry = a[:, 1] - (ay * a[:, 3] + by)
        res = np.hypot(rx, ry)
        report["fit"] = {"x": {"a": ax, "b": bx}, "y": {"a": ay, "b": by}}
        report["residual_m"] = {"median": round(float(np.median(res)), 5),
                                "p90": round(float(np.percentile(res, 90)), 5),
                                "max": round(float(res.max()), 5)}
        # is there a cross term? (would mean the view is tilted enough to matter)
        A = np.c_[a[:, 2], a[:, 3], np.ones(len(a))]
        cx, *_ = np.linalg.lstsq(A, a[:, 0], rcond=None)
        cy, *_ = np.linalg.lstsq(A, a[:, 1], rcond=None)
        rx2 = a[:, 0] - A @ cx
        ry2 = a[:, 1] - A @ cy
        report["with_cross_terms"] = {
            "x_coeff_px_py": [round(float(cx[0]), 6), round(float(cx[1]), 6)],
            "y_coeff_px_py": [round(float(cy[0]), 6), round(float(cy[1]), 6)],
            "residual_median_m": round(float(np.median(np.hypot(rx2, ry2))), 5)}
        print("linear fit  x = %.5f*px + %.4f   y = %.5f*py + %.4f"
              % (ax, bx, ay, by), flush=True)
        print("residual    median %.4f m  p90 %.4f  max %.4f"
              % (report["residual_m"]["median"], report["residual_m"]["p90"],
                 report["residual_m"]["max"]), flush=True)
        print("cross terms px/py in x: %.6f, in y: %.6f  (near 0 => no shear)"
              % (cx[1], cy[0]), flush=True)
        print("mm per pixel: x %.2f  y %.2f"
              % (abs(ax) * 1000, abs(ay) * 1000), flush=True)

    for d in det:
        print("  puck (%+.2f,%+.2f) -> px=%s py=%s area=%s"
              % (d["x"], d["y"],
                 "None" if d["px"] is None else "%.1f" % d["px"],
                 "None" if d["py"] is None else "%.1f" % d["py"],
                 d.get("area", "-")))

    # save one reference frame with the puck at the centre of our half
    task.puck_physics.set_pose(sapien.Pose(np.array([0.0, -0.20, z], np.float32),
                                          np.array([1.0, 0.0, 0.0, 0.0], np.float32)))
    for _ in range(2):
        task._step()
    img = frame(task, cam)
    try:
        from PIL import Image
        Image.fromarray(img).save(os.path.join(out_dir, "ref_frame.png"))
    except Exception as exc:
        report["save_error"] = str(exc)

    json.dump(report, open(os.path.join(out_dir, "calib.json"), "w"), indent=1)
    print("CALIB_DONE", flush=True)


if __name__ == "__main__":
    main()
