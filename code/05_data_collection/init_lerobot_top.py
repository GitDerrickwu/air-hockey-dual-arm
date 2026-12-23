#!/usr/bin/env python3
"""Create an EMPTY LeRobot v2.1 dataset skeleton for the bird's-eye duel data.

The existing converter only appends to an existing dataset, so a fresh one needs
its meta written first.  The only structural difference from the old single-arm
set is the head camera: 240x240 (square, so the 224x224 resize is uniform) instead
of 240x320.

usage: python init_lerobot_top.py [--dataset DIR] [--link-name airhockey_top]
"""
import argparse
import json
import os
from pathlib import Path

TASK = "Intercept the incoming puck and shoot it into the opponent goal."


def video_feature(h, w):
    return {"dtype": "video", "shape": [3, h, w], "names": None,
            "info": {"video.height": h, "video.width": w, "video.codec": "av1",
                     "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                     "video.fps": 25, "video.channels": 3, "has_audio": False}}


def scalar(dtype):
    return {"dtype": dtype, "shape": [1], "names": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/data1/<USER>/lerobot_top")
    ap.add_argument("--link-name", default="airhockey_top")
    ap.add_argument("--head", default="240x240", help="head camera HxW")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    h, w = (int(v) for v in args.head.split("x"))
    ds = Path(args.dataset)
    if (ds / "meta" / "info.json").exists() and not args.force:
        print("exists, use --force to rewrite:", ds)
        return
    for sub in ("data/chunk-000",
                "videos/chunk-000/observation.images.cam_high",
                "videos/chunk-000/observation.images.cam_left_wrist",
                "videos/chunk-000/observation.images.cam_right_wrist",
                "meta"):
        (ds / sub).mkdir(parents=True, exist_ok=True)

    info = {
        "codebase_version": "v2.1",
        "robot_type": "aubo_i5h_single_top",
        "total_episodes": 0,
        "total_frames": 0,
        "total_tasks": 1,
        "total_videos": 0,
        "total_chunks": 1,
        "chunks_size": 2000,
        "fps": 25,
        "splits": {"train": "0:0"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.cam_high": video_feature(h, w),
            "observation.images.cam_left_wrist": video_feature(240, 320),
            "observation.images.cam_right_wrist": video_feature(240, 320),
            "observation.state": {"dtype": "float32", "shape": [7], "names": None},
            "action": {"dtype": "float32", "shape": [7], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": scalar("int64"),
            "episode_index": scalar("int64"),
            "index": scalar("int64"),
            "coarse_task_index": scalar("int64"),
            "task_index": scalar("int64"),
            "coarse_quality_index": scalar("int64"),
            "quality_index": scalar("int64"),
        },
    }
    (ds / "meta" / "info.json").write_text(json.dumps(info, indent=1))
    (ds / "meta" / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": TASK}) + "\n")
    (ds / "meta" / "episodes.jsonl").write_text("")
    (ds / "meta" / "episodes_stats.jsonl").write_text("")

    home = os.environ.get("HF_LEROBOT_HOME", "/data1/<USER>/lerobot_data")
    link = Path(home) / args.link_name
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(ds)
    print("created %s  -> %s  (repo_id=%s)" % (ds, link, args.link_name))
    print(json.dumps({k: v for k, v in info.items() if k != "features"}, indent=1))


if __name__ == "__main__":
    main()
