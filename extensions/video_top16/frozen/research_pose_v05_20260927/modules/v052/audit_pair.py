"""Compare cached initial geometry against exact legacy geometry on one frame."""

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
from tools.pose_speedup_v041.geometry import anchors, project, to_camera, visible
from tools.pose_speedup_v041.refine import assign, input_points
from geometry_cache import select_B_cached


def main():
    frame = int(sys.argv[1]) if len(sys.argv) > 1 else 17
    rows = (DATA / "observations.jsonl").read_text(encoding="utf-8").splitlines()
    observation = json.loads(rows[frame])
    data, _ = input_points(observation)
    core = np.load(LIBRARY / "core.npy", mmap_mode="r")
    details = {}
    starts, selection = select_B_cached(observation, LIBRARY, audit_details=details)
    pool = details["pool_ids"]
    rng = np.random.default_rng(2026092752 + frame)
    chosen = (np.arange(len(pool)) if len(sys.argv) > 2 and sys.argv[2] == "all" else
              np.unique(np.r_[np.arange(min(32, len(pool))), rng.choice(len(pool), min(224, len(pool)), replace=False)]))
    counts = {"projection_mismatch": 0, "visibility_mismatch": 0, "assignment_mismatch": 0, "support_mismatch": 0}
    max_projection_px = 0.0
    max_score_error = 0.0
    examples = []
    anchor = anchors(observation["observed_rois"][0]["roi"])[0]
    for row in chosen:
        index = int(pool[row])
        q = to_camera(core[index], anchor, data["K"])
        direct_uv, depth = project(q, data["K"])
        direct_mask = visible(q, data["K"], data["image"])
        cached_mask = details["visible"][row]
        common = direct_mask & cached_mask
        uv_error = float(np.max(np.abs(direct_uv[common] - details["uv"][row][common]))) if np.any(common) else 0.0
        max_projection_px = max(max_projection_px, uv_error)
        mismatch = not np.array_equal(direct_mask, cached_mask)
        old_score, _, old_support = assign(q, data)
        new_score = float(details["scores"][row])
        new_support = int(details["supports"][row])
        score_error = abs(old_score - new_score)
        max_score_error = max(max_score_error, score_error)
        counts["projection_mismatch"] += uv_error > 1e-8
        counts["visibility_mismatch"] += mismatch
        counts["assignment_mismatch"] += score_error > 1e-8
        counts["support_mismatch"] += old_support != new_support
        if (mismatch or score_error > 1e-8 or uv_error > 1e-8) and len(examples) < 10:
            examples.append({"index": index, "uv_error_px": uv_error,
                             "reference_mask": direct_mask.tolist(), "cached_mask": cached_mask.tolist(),
                             "score_error": score_error, "reference_support": old_support,
                             "cached_support": new_support})
    result = {"frame": frame, "checked_pool_rows": len(chosen), "pool": len(pool),
              "max_projection_error_px": max_projection_px, "max_assignment_score_error": max_score_error,
              "counts": counts, "examples": examples, "selected_template_ids": selection["template_ids"]}
    dest = Path(__file__).resolve().parent / f"pair_{frame:04d}.json"
    dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
