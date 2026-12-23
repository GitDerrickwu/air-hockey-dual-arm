#!/usr/bin/env python3
"""Convert DAgger npz frames into LeRobot v2.1 episodes.

Only expert-labelled frames (tag==1) are kept: these are the on-policy states
the student actually reached, paired with the expert's corrective action.

For each npz episode:
  videos/chunk-000/observation.images.cam_high/episode_XXXXXX.mp4   <- image[:,0]
  videos/chunk-000/observation.images.cam_right_wrist/...           <- wrist
  videos/chunk-000/observation.images.cam_left_wrist/...            <- wrist (unused by model)
  data/chunk-000/episode_XXXXXX.parquet  (state/action/index/meta)

Appends to an EXISTING dataset: renumbers from --start-episode, increments meta.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CANON = "Intercept the incoming puck and shoot it into the opponent goal."


def write_video(path, frames, fps=25):
    import imageio.v2 as iio
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.mimsave(str(path), frames, fps=fps, macro_block_size=1, codec="libx264",
                output_params=["-crf", "18", "-pix_fmt", "yuv420p"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir with seed_*.npz + summary.json")
    ap.add_argument("--dataset", default="/data1/<USER>/lerobot_hockey")
    ap.add_argument("--start-episode", type=int, default=1200)
    ap.add_argument("--repeat", type=int, default=1, help="duplicate each episode N times (oversample)")
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--tag-filter", type=int, default=1, help="which tag to keep (1=expert, 0=student, -1=all)")
    args = ap.parse_args()

    src = Path(args.src)
    ds = Path(args.dataset)
    (ds / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    for k in ("observation.images.cam_high", "observation.images.cam_left_wrist",
              "observation.images.cam_right_wrist"):
        (ds / "videos" / "chunk-000" / k).mkdir(parents=True, exist_ok=True)

    info = json.loads((ds / "meta" / "info.json").read_text())
    episodes = [json.loads(l) for l in (ds / "meta" / "episodes.jsonl").read_text().splitlines() if l.strip()]
    tasks = [json.loads(l) for l in (ds / "meta" / "tasks.jsonl").read_text().splitlines() if l.strip()]
    task_index = 0
    for t in tasks:
        if t["task"] == CANON:
            task_index = t["task_index"]
            break

    # global index base
    gidx = 0
    for p in sorted((ds / "data" / "chunk-000").glob("episode_*.parquet")):
        tbl = pq.read_table(p, columns=["index"])
        if tbl.num_rows:
            gidx = max(gidx, int(tbl["index"][-1].as_py()) + 1)

    ep = args.start_episode
    total_frames = 0
    added = 0
    for npz in sorted(src.glob("seed_*.npz")):
        d = np.load(npz)
        img = d["image"]                  # (T,2,240,320,3)
        wrist = d["wrist"]                # (T,240,320,3)
        state = d["state"].astype(np.float32)
        action = d["action"].astype(np.float32)
        tag = d["tag"]
        if args.tag_filter >= 0:
            sel = np.where(tag == args.tag_filter)[0]
        else:
            sel = np.arange(len(tag))
        if len(sel) < args.min_frames:
            continue
        im_head = img[sel, 1]             # current head frame
        for rep in range(args.repeat):
            eid = ep
            n = len(sel)
            # videos
            write_video(ds / "videos" / "chunk-000" / "observation.images.cam_high" / ("episode_%06d.mp4" % eid),
                        im_head)
            write_video(ds / "videos" / "chunk-000" / "observation.images.cam_right_wrist" / ("episode_%06d.mp4" % eid),
                        wrist[sel])
            write_video(ds / "videos" / "chunk-000" / "observation.images.cam_left_wrist" / ("episode_%06d.mp4" % eid),
                        wrist[sel])
            # parquet
            st = [list(map(float, x)) for x in state[sel]]
            ac = [list(map(float, x)) for x in action[sel]]
            ts = [round(i / 25.0, 4) for i in range(n)]
            fi = list(range(n))
            ei = [eid] * n
            gi = list(range(gidx, gidx + n))
            ct = [0] * n
            ti = [task_index] * n
            cq = [0] * n
            qq = [0] * n
            table = pa.table({
                "observation.state": pa.array(st, type=pa.list_(pa.float32(), 7)),
                "action": pa.array(ac, type=pa.list_(pa.float32(), 7)),
                "timestamp": pa.array(ts, type=pa.float32()),
                "frame_index": pa.array(fi, type=pa.int64()),
                "episode_index": pa.array(ei, type=pa.int64()),
                "index": pa.array(gi, type=pa.int64()),
                "coarse_task_index": pa.array(ct, type=pa.int64()),
                "task_index": pa.array(ti, type=pa.int64()),
                "coarse_quality_index": pa.array(cq, type=pa.int64()),
                "quality_index": pa.array(qq, type=pa.int64()),
            })
            pq.write_table(table, ds / "data" / "chunk-000" / ("episode_%06d.parquet" % eid))
            episodes.append({"episode_index": eid, "length": n, "tasks": [task_index]})
            gidx += n
            total_frames += n
            ep += 1
            added += 1

    info["total_episodes"] = len(episodes)
    info["total_frames"] = info.get("total_frames", 0) + total_frames
    (ds / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    (ds / "meta" / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in episodes) + "\n")
    print("added %d episodes, %d frames (episode %d..%d)" %
          (added, total_frames, args.start_episode, ep - 1))


if __name__ == "__main__":
    main()
