#!/usr/bin/env python3
"""Remove v2 DAgger episodes (1200-1435, student+expert mixed) from the
LeRobot dataset so v3 (expert-only) can append from episode 1200.
Keeps base episodes 0-1199 intact. Backs up meta first.
"""
import json
import shutil
from pathlib import Path

DS = Path("/data1/<USER>/lerobot_hockey")
KEEP = 1200  # keep episode_index < KEEP

meta = DS / "meta"
bak = meta / "bak_before_v3"
bak.mkdir(parents=True, exist_ok=True)
for name in ("episodes.jsonl", "episodes_stats.jsonl", "info.json"):
    src = meta / name
    if src.exists():
        shutil.copy2(src, bak / name)
print("meta backed up to", bak)

ep_path = meta / "episodes.jsonl"
eps = [json.loads(l) for l in ep_path.read_text().splitlines() if l.strip()]
n_before = len(eps)
eps = [e for e in eps if e["episode_index"] < KEEP]
ep_path.write_text("\n".join(json.dumps(e) for e in eps) + "\n")
print("episodes.jsonl: %d -> %d" % (n_before, len(eps)))

st_path = meta / "episodes_stats.jsonl"
if st_path.exists():
    sts = [json.loads(l) for l in st_path.read_text().splitlines() if l.strip()]
    n0 = len(sts)
    sts = [s for s in sts if s["episode_index"] < KEEP]
    st_path.write_text("\n".join(json.dumps(s) for s in sts) + "\n")
    print("episodes_stats.jsonl: %d -> %d" % (n0, len(sts)))

total_frames = sum(e["length"] for e in eps)
info = json.loads((meta / "info.json").read_text())
info["total_episodes"] = len(eps)
info["total_frames"] = total_frames
(meta / "info.json").write_text(json.dumps(info, indent=2))
print("info.json: episodes=%d frames=%d" % (len(eps), total_frames))

removed = 0
for sub in ("data/chunk-000",
            "videos/chunk-000/observation.images.cam_high",
            "videos/chunk-000/observation.images.cam_right_wrist",
            "videos/chunk-000/observation.images.cam_left_wrist"):
    d = DS / sub
    if not d.exists():
        continue
    for p in (d.glob("episode_*.parquet") if "data" in sub else d.glob("episode_*.mp4")):
        try:
            idx = int(p.stem.split("_")[-1])
        except ValueError:
            continue
        if idx >= KEEP:
            p.unlink()
            removed += 1
print("deleted %d v2 episode files (index >= %d)" % (removed, KEEP))
print("DONE")
