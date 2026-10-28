"""One-frame check for the v0.5.3 -> v0.5.2 -> v0.5.4 adapter."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("D:/Projects/other/GodsEye")
for path in (
    ROOT / "handoff_20260910/rubiks-cube-perception",
    ROOT / "research_pose_v041_20260927",
    ROOT / "research_pose_v042_20260927",
    ROOT / "research_pose_v0421_20260927",
    ROOT / "research_pose_v05_20260927",
):
    sys.path.insert(0, str(path))

from tools.pose_speedup_v05.baseline import DATA, LIBRARY, prepare_legacy_config

prepare_legacy_config()
from geometry_cache import prepare_pool_cached, rank_pool_cached, select_B_cached


def main():
    frame = 17
    with (DATA / "observations.jsonl").open(encoding="utf-8") as stream:
        observation = json.loads(next(row for i, row in enumerate(stream) if i == frame))
    audit = {}
    direct, direct_meta = select_B_cached(observation, LIBRARY, audit_details=audit)
    prepared = prepare_pool_cached(observation, LIBRARY, audit["pool"])
    separate, separate_meta = rank_pool_cached(observation, LIBRARY, audit["pool"], prepared=prepared)
    direct_q = np.asarray(direct)
    separate_q = np.asarray(separate)
    safe = ~prepared["needs_fallback"]
    safe_visible = safe[:, None] & prepared["visible"]
    report = {
        "frame": frame,
        "pool_size": len(audit["pool"]),
        "same_ids": direct_meta["template_ids"] == separate_meta["template_ids"],
        "same_meta": direct_meta == separate_meta,
        "max_start_difference": float(np.max(np.abs(direct_q - separate_q))),
        "same_prepared_indices": np.array_equal(prepared["indices"], audit["pool_ids"]),
        "max_safe_visible_uv_difference_px": (float(np.max(np.abs(prepared["uv"][safe_visible] - audit["uv"][safe_visible])))
                                              if np.any(safe_visible) else 0.0),
        "same_prepared_visibility": np.array_equal(prepared["visible"], audit["visible"]),
        "same_fallback_flags": np.array_equal(prepared["needs_fallback"], audit["needs_fallback"]),
    }
    print(json.dumps(report, indent=2))
    if not all((report["same_ids"], report["same_meta"], report["same_prepared_indices"],
                report["same_prepared_visibility"], report["same_fallback_flags"])) or report["max_start_difference"] > 0:
        raise AssertionError("Composable interface changed the original result")


if __name__ == "__main__":
    main()
