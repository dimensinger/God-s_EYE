"""Small paired check before the fixed-100 and full-500 comparisons."""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("D:/Projects/other/GodsEye")
for path in (
    ROOT / "handoff_20260910/rubiks-cube-perception",
    ROOT / "research_pose_v041_20260927",
    ROOT / "research_pose_v042_20260927",
    ROOT / "research_pose_v0421_20260927",
    ROOT / "research_pose_v05_20260927",
):
    sys.path.insert(0, str(path))

from tools.pose_speedup_v05.baseline import Context, DATA, LIBRARY, prepare_legacy_config

prepare_legacy_config()
from tools.pose_speedup_v041.coverage import select_B
from geometry_cache import MAX_MODEL_RADIUS, select_B_cached


def main():
    frame = int(sys.argv[1]) if len(sys.argv) > 1 else 17
    with (DATA / "observations.jsonl").open(encoding="utf-8") as stream:
        observation = json.loads(next(row for i, row in enumerate(stream) if i == frame))
    first = time.perf_counter()
    original, old_meta = select_B(observation, LIBRARY)
    old_time = (time.perf_counter() - first) * 1000
    stats = {}
    first = time.perf_counter()
    updated, new_meta = select_B_cached(observation, LIBRARY, statistics=stats)
    new_time = (time.perf_counter() - first) * 1000
    report = {
        "frame": frame,
        "radius": MAX_MODEL_RADIUS,
        "same_template_ids": old_meta.get("template_ids") == new_meta.get("template_ids"),
        "old_template_ids": old_meta.get("template_ids"),
        "new_template_ids": new_meta.get("template_ids"),
        "old_ms": old_time,
        "new_ms": new_time,
        "stats": stats,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
