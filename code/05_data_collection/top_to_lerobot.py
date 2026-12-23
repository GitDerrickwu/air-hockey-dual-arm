#!/usr/bin/env python3
"""Convert bird's-eye expert npz episodes into a FRESH LeRobot v2.1 dataset.

Input  (from duel_collect_top.py):  seed_*.npz with
  image  (T,2,240,240,3)   head stack: [prev, curr] -> we store curr
  wrist  (T,240,320,3)
  state  (T,7)  action (T,7)  tag (T,) int8   seed

Output (appends into /data1/<USER>/lerobot_top):
  videos/chunk-000/observation.images.cam_high/episode_XXXXXX.mp4      (240x240)
  videos/chunk-000/observation.images.cam_right_wrist/episode_XXXXXX.mp4
  videos/chunk-000/observation.images.cam_left_wrist/episode_XXXXXX.mp4  (mirror)
  data/chunk-000/episode_XXXXXX.parquet

All frames with tag == --tag-filter are kept (default 1 = expert frames).
meta info.json / episodes.jsonl are rewritten to match what was written.
"""
import argparse
import json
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
    ap.add_argument("--src", required=True)
    ap.add_argument("--dataset", default="/data1/<USER>/lerobot_top")
    ap.add_argument("--start-episode", type=int, default=0)
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--tag-filter", type=int, default=1, help="1=expert, -1=all")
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

    ep = max(args.start_episode, len(episodes))
    gidx = sum(e["length"] for e in episodes)

    total_frames = 0
    added = 0
    for npz in sorted(src.glob("seed_*.npz")):
        d = np.load(npz)
        img = d["image"]                     # (T,2,240,240,3)
        wrist = d["wrist"]                   # (T,240,320,3)
        state = d["state"].astype(np.float32)
        action = d["action"].astype(np.float32)
        tag = d["tag"]
        sel = np.where(tag == args.tag_filter)[0] if args.tag_filter >= 0 else np.arange(len(tag))
        if len(sel) < args.min_frames:
            print("skip %s: %d frames" % (npz.name, len(sel)))
            continue
        im_head = img[sel, 1]                # current head frame
        eid = ep
        n = len(sel)
        write_video(ds / "videos" / "chunk-000" / "observation.images.cam_high" / ("episode_%06d.mp4" % eid), im_head)
        write_video(ds / "videos" / "chunk-000" / "observation.images.cam_right_wrist" / ("episode_%06d.mp4" % eid), wrist[sel])
        write_video(ds / "videos" / "chunk-000" / "observation.images.cam_left_wrist" / ("episode_%06d.mp4" % eid), wrist[sel])

        ts = [round(i / 25.0, 4) for i in range(n)]
        table = pa.table({
            "observation.state": pa.array([list(map(float, x)) for x in state[sel]], type=pa.list_(pa.float32(), 7)),
            "action": pa.array([list(map(float, x)) for x in action[sel]], type=pa.list_(pa.float32(), 7)),
            "timestamp": pa.array(ts, type=pa.float32()),
            "frame_index": pa.array(list(range(n)), type=pa.int64()),
            "episode_index": pa.array([eid] * n, type=pa.int64()),
            "index": pa.array(list(range(gidx, gidx + n)), type=pa.int64()),
            "coarse_task_index": pa.array([0] * n, type=pa.int64()),
            "task_index": pa.array([task_index] * n, type=pa.int64()),
            "coarse_quality_index": pa.array([0] * n, type=pa.int64()),
            "quality_index": pa.array([0] * n, type=pa.int64()),
        })
        pq.write_table(table, ds / "data" / "chunk-000" / ("episode_%06d.parquet" % eid))

        episodes.append({"episode_index": eid, "length": n, "tasks": [task_index]})
        gidx += n
        total_frames += n
        ep += 1
        added += 1

    info["total_episodes"] = len(episodes)
    info["total_frames"] = total_frames
    info["total_videos"] = len(episodes) * 3
    info["splits"]["train"] = "0:%d" % len(episodes)
    (ds / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    (ds / "meta" / "episodes.jsonl").write_text(
        "\n".join(json.dumps(e) for e in episodes) + "\n")
    print("added %d episodes, %d frames (episode 0..%d)" % (added, total_frames, ep - 1))


if __name__ == "__main__":
    main()
