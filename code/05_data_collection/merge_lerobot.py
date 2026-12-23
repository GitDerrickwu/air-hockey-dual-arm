#!/usr/bin/env python3
"""Merge 16 LeRobot v2.1 shards into a single dataset.

Renumbers episode_index / index columns in parquet, symlinks videos,
rewrites meta (info/tasks/episodes).
"""
import json
import pathlib
import shutil
import sys

import pyarrow as pa
import pyarrow.parquet as pq

SRC = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/data1/<USER>/airhockey_backup/lerobot")
OUT = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/data1/<USER>/lerobot_hockey")
CANON = "Intercept the incoming puck and shoot it into the opponent goal."
VIDEO_KEYS = [
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
]

parts = sorted([p for p in SRC.glob("part*") if p.is_dir()])
if not parts:
    raise SystemExit(f"no part dirs under {SRC}")
print(f"parts: {len(parts)}")

if OUT.exists():
    print(f"removing existing {OUT}")
    shutil.rmtree(OUT)
(OUT / "meta").mkdir(parents=True)
(OUT / "data" / "chunk-000").mkdir(parents=True)
for k in VIDEO_KEYS:
    (OUT / "videos" / "chunk-000" / k).mkdir(parents=True)

template_info = json.loads((parts[0] / "meta" / "info.json").read_text())

episodes = []
g = 0
total_frames = 0
for part in parts:
    info = json.loads((part / "meta" / "info.json").read_text())
    chunk = info.get("chunks_size", 1000)
    eps = [json.loads(l) for l in (part / "meta" / "episodes.jsonl").read_text().splitlines() if l.strip()]
    for e in eps:
        ep = e["episode_index"]
        length = e["length"]
        src_pq = part / "data" / f"chunk-{ep // chunk:03d}" / f"episode_{ep:06d}.parquet"
        if not src_pq.exists():
            raise SystemExit(f"missing parquet {src_pq}")
        table = pq.read_table(src_pq)
        n = table.num_rows
        if n != length:
            raise SystemExit(f"length mismatch {src_pq}: meta={length} parquet={n}")
        names = table.column_names
        if "episode_index" in names:
            table = table.set_column(names.index("episode_index"), "episode_index",
                                     pa.array([g] * n, type=pa.int64()))
        if "index" in names:
            table = table.set_column(names.index("index"), "index",
                                     pa.array(list(range(total_frames, total_frames + n)), type=pa.int64()))
        pq.write_table(table, OUT / "data" / "chunk-000" / f"episode_{g:06d}.parquet")
        for k in VIDEO_KEYS:
            src_v = part / "videos" / f"chunk-{ep // chunk:03d}" / k / f"episode_{ep:06d}.mp4"
            if not src_v.exists():
                raise SystemExit(f"missing video {src_v}")
            dst_v = OUT / "videos" / "chunk-000" / k / f"episode_{g:06d}.mp4"
            dst_v.symlink_to(src_v.resolve())
        episodes.append({"episode_index": g, "tasks": [CANON], "length": length})
        total_frames += length
        g += 1
    print(f"  {part.name}: cumulative episodes={g} frames={total_frames}")

chunks_size = 2000
info = dict(template_info)
info.update({
    "total_episodes": g,
    "total_frames": total_frames,
    "total_tasks": 1,
    "total_videos": g * len(VIDEO_KEYS),
    "total_chunks": 1,
    "chunks_size": chunks_size,
    "splits": {"train": f"0:{g}"},
})
(OUT / "meta" / "info.json").write_text(json.dumps(info, indent=4))
(OUT / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": CANON}) + "\n")
with (OUT / "meta" / "episodes.jsonl").open("w") as f:
    for e in episodes:
        f.write(json.dumps(e) + "\n")

print(f"\nDONE episodes={g} frames={total_frames}")
print(f"out={OUT}")
