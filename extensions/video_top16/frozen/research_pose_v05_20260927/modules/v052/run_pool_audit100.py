"""Resumable exact audit of every fine-pool item on the fixed 100 frames."""

import json
import os
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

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

from tools.pose_speedup_v05.baseline import DATA, LIBRARY, fixed_100, prepare_legacy_config

prepare_legacy_config()
from tools.pose_speedup_v041.geometry import anchors, project, to_camera, visible
from tools.pose_speedup_v041.refine import assign as reference_assign, candidate, input_points
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from geometry_cache import assign_cached, select_B_cached, valid_initial

OUT = Path(__file__).resolve().parent / "artifacts" / "pool100"


def check_one(observation, frame_index, core):
    data, state = input_points(observation)
    details = {}
    stats = {}
    starts, selection = select_B_cached(observation, LIBRARY, audit_details=details, statistics=stats)
    pool = details.get("pool_ids", np.empty(0, dtype=int))
    if len(pool) == 0:
        return dict(frame_index=frame_index, checked=0, state=state,
                    maximum_projection_error_px=0.0, maximum_score_error=0.0,
                    visibility_mismatches=0, support_mismatches=0,
                    guard_mismatches=0, visibility_fallback=0, failing_items=[])
    anchor = anchors(observation["observed_rois"][0]["roi"])[0]
    guard = SurfaceGuard()
    counts = dict(visibility_mismatches=0, support_mismatches=0, guard_mismatches=0)
    maximum_projection_error = 0.0
    maximum_score_error = 0.0
    examples = []
    for row, index in enumerate(pool):
        q = to_camera(core[index], anchor, data["K"])
        direct_uv, _ = project(q, data["K"])
        direct_mask = visible(q, data["K"], data["image"])
        cached_uv = details["uv"][row]
        cached_mask = details["visible"][row]
        common = direct_mask & cached_mask
        projection_error = (float(np.max(np.abs(direct_uv[common] - cached_uv[common])))
                            if np.any(common) else 0.0)
        maximum_projection_error = max(maximum_projection_error, projection_error)
        direct_score, _, direct_support = reference_assign(q, data)
        cached_score, _, cached_support = assign_cached(cached_uv, cached_mask, data)
        score_error = abs(direct_score - cached_score)
        maximum_score_error = max(maximum_score_error, score_error)
        true_valid = guard.valid(candidate(q), "pool_audit")
        fast_valid, _ = valid_initial(q, SurfaceGuard())
        counts["visibility_mismatches"] += not np.array_equal(direct_mask, cached_mask)
        counts["support_mismatches"] += direct_support != cached_support
        counts["guard_mismatches"] += true_valid != fast_valid
        if (projection_error > 1e-8 or score_error > 1e-8
            or not np.array_equal(direct_mask, cached_mask)
            or direct_support != cached_support or true_valid != fast_valid):
            if len(examples) < 16:
                examples.append(dict(template_id=int(index), projection_error_px=projection_error,
                                     score_error=score_error,
                                     direct_mask=direct_mask.tolist(), cached_mask=cached_mask.tolist(),
                                     direct_support=direct_support, cached_support=cached_support,
                                     direct_guard=true_valid, shortcut_guard=fast_valid))
    return dict(frame_index=frame_index, checked=len(pool), state=state,
                maximum_projection_error_px=maximum_projection_error,
                maximum_score_error=maximum_score_error,
                visibility_fallback=stats.get("visibility_fallback", 0),
                **counts, failing_items=examples)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    indices = list(fixed_100())
    observations = [json.loads(line) for line in (DATA / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    core = np.load(LIBRARY / "core.npy", mmap_mode="r")
    started = time.perf_counter()
    for position, index in enumerate(indices, 1):
        path = OUT / f"{index:04d}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if "visibility_fallback" not in row:
                row = check_one(observations[index], index, core)
                path.write_text(json.dumps(row, indent=2), encoding="utf-8")
        else:
            row = check_one(observations[index], index, core)
            path.write_text(json.dumps(row, indent=2), encoding="utf-8")
        if row["failing_items"]:
            raise AssertionError(f"Fine-pool difference in frame {index}: {row['failing_items'][0]}")
        if position % 5 == 0 or position == len(indices):
            print(f"pool100 {position}/{len(indices)} elapsed_s={time.perf_counter()-started:.1f}", flush=True)
    rows = [json.loads((OUT / f"{index:04d}.json").read_text(encoding="utf-8")) for index in indices]
    summary = dict(frames=len(rows), total_pool_items=sum(row["checked"] for row in rows),
                   maximum_projection_error_px=max(row["maximum_projection_error_px"] for row in rows),
                   maximum_score_error=max(row["maximum_score_error"] for row in rows),
                   visibility_mismatches=sum(row["visibility_mismatches"] for row in rows),
                   support_mismatches=sum(row["support_mismatches"] for row in rows),
                   guard_mismatches=sum(row["guard_mismatches"] for row in rows),
                   fallback_total=sum(row.get("visibility_fallback", 0) for row in rows),
                   fallback_p50=float(np.median([row.get("visibility_fallback", 0) for row in rows])),
                   fallback_p95=float(np.percentile([row.get("visibility_fallback", 0) for row in rows], 95)),
                   fallback_max=max(row.get("visibility_fallback", 0) for row in rows),
                   empty_pool_frames=[row["frame_index"] for row in rows if row["checked"] == 0])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
