"""Concatenate per-part episodes_stats.jsonl with globally renumbered episode_index."""
import json
import pathlib
import sys

SRC = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/data1/<USER>/airhockey_backup/lerobot")
OUT = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/data1/<USER>/lerobot_hockey")

parts = sorted([p for p in SRC.glob("part*") if p.is_dir()])
out_path = OUT / "meta" / "episodes_stats.jsonl"
g = 0
n = 0
with out_path.open("w") as fout:
    for part in parts:
        p = part / "meta" / "episodes_stats.jsonl"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            item["episode_index"] = g
            fout.write(json.dumps(item) + "\n")
            g += 1
            n += 1
print(f"wrote {n} episode stat entries -> {out_path}")
