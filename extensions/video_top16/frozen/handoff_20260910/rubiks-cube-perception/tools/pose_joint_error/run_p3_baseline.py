"""Run frozen B0 on joint-error observations with lineage and multi-ROI handling."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from tools.top64_uniform_error.solver import solve_observation
from tools.top64_uniform_error.recall_improve.lineage import (
    LineageWriter,
    input_fingerprint,
)
from tools.top64_uniform_error.recall_v2.geometry_metric import (
    candidate_geometry_state,
    bottleneck_matching_distance,
)

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def empty_result():
    return {
        "candidates": [],
        "observed_point_count": 0,
        "evidence_candidate_count": 0,
        "prior_only_count": 0,
        "candidate_limit": 16,
        "empty_slots": 16,
        "status": "UNOBSERVED",
        "timings": {"total_ms": 0.0},
        "work_counts": {},
        "input_truncated": {"vertices": 0, "centers": 0},
        "generation": {"reason": "NO_LOCALIZATION_ROI"},
    }
def sub_observation(record, box):
    points = box.get("points", {})
    centers = points.get("center", [])
    vertices = points.get("vertex", [])
    return {
        "frame_key": record["frame_key"],
        "K": record["K"],
        "image_size": record["image_size"],
        "vertices_xy": [p["xy_full"] for p in vertices],
        "centers_xy": [p["xy_full"] for p in centers],
        "timestamp_s": record.get("timestamp_s"),
    }


def candidate_rank(candidate):
    return (
        -int(candidate.get("observation_support", 0)),
        float(candidate.get("point_cost", float("inf"))),
        int(candidate.get("_roi_index", 0)),
        str(candidate.get("candidate_id", "")),
    )


def candidate_projection(candidate, K):
    state = candidate_geometry_state(candidate, K)
    if not state["valid"]:
        return None
    return state["corners_xy"], state["centers_xy"]


def geometry_duplicate(candidate, kept, K, tolerance=0.5):
    projected = candidate_projection(candidate, K)
    if projected is None:
        return True
    corners, centers = projected
    for other in kept:
        other_projected = candidate_projection(other, K)
        if other_projected is None:
            continue
        oc, on = other_projected
        if (bottleneck_matching_distance(corners, oc) <= tolerance
                and bottleneck_matching_distance(centers, on) <= tolerance):
            return True
    return False
def solve_one_roi(record, cfg, trace_dir, trace_key):
    writer = LineageWriter(trace_dir, trace_key, enabled=True)
    writer.input_fp = input_fingerprint(record)
    try:
        result = solve_observation(record, cfg, trace=writer)
    finally:
        writer.close()
    return result


def solve_frame(record, cfg, trace_dir):
    boxes = record.get("observed_rois")
    if boxes is None:
        boxes = []
        if record.get("observed_roi_xyxy") is not None:
            boxes = [{
                "roi_id": 0,
                "role": "legacy",
                "roi": record.get("observed_roi_xyxy"),
                "points": {
                    "center": record.get("center_observations", []),
                    "vertex": record.get("vertex_observations", []),
                },
            }]
    if len(boxes) == 0:
        return empty_result()
    if len(boxes) == 1:
        sub = sub_observation(record, boxes[0])
        result = solve_one_roi(
            sub, cfg, trace_dir, record["frame_key"])
        result["roi_runs"] = [{
            "roi_index": 0,
            "role": boxes[0].get("role"),
            "candidate_count": len(result["candidates"]),
            "status": result["status"],
        }]
        return result

    started = time.perf_counter()
    all_candidates = []
    roi_runs = []
    total_points = 0
    total_ms = 0.0
    total_extra_ms = 0.0
    for index, box in enumerate(boxes):
        sub = sub_observation(record, box)
        roi_cfg = dict(cfg)
        remaining = max(0.0, 14.0 - total_extra_ms)
        if remaining <= 2.0:
            roi_cfg["enable_middle_angle_sweep"] = False
        elif roi_cfg.get("enable_middle_angle_sweep", False):
            roi_cfg["middle_angle_sweep_budget_ms"] = min(
                float(roi_cfg.get("middle_angle_sweep_budget_ms", 8.0)),
                remaining - 2.0,
            )
        result = solve_one_roi(
            sub, roi_cfg, trace_dir,
            record["frame_key"] + "::roi%d" % index)
        total_points += result["observed_point_count"]
        total_ms += float(result["timings"].get("total_ms", 0.0))
        roi_extra_ms = float(result.get("generation", {}).get(
            "candidate_diversity_extra_ms", 0.0))
        total_extra_ms += roi_extra_ms
        roi_runs.append({
            "roi_index": index,
            "role": box.get("role"),
            "candidate_count": len(result["candidates"]),
            "status": result["status"],
            "candidate_diversity_extra_ms": roi_extra_ms,
        })
        for candidate in result["candidates"]:
            item = dict(candidate)
            item["_roi_index"] = index
            all_candidates.append(item)
    K = np.asarray(record["K"], float)
    merged = []
    for candidate in sorted(all_candidates, key=candidate_rank):
        if not geometry_duplicate(candidate, merged, K):
            merged.append(candidate)
        if len(merged) >= int(cfg["final_limit"]):
            break
    for rank, candidate in enumerate(merged, 1):
        candidate["rank"] = rank
        candidate.pop("_roi_index", None)
    evidence = sum(
        candidate.get("source") != "global_prior"
        for candidate in merged)
    return {
        "candidates": merged,
        "observed_point_count": total_points,
        "evidence_candidate_count": evidence,
        "prior_only_count": len(merged) - evidence,
        "candidate_limit": int(cfg["final_limit"]),
        "empty_slots": int(cfg["final_limit"]) - len(merged),
        "status": "OK" if total_points else "UNOBSERVED",
        "timings": {
            "total_ms": 1000.0 * (time.perf_counter() - started),
            "sum_roi_solver_ms": total_ms,
        },
        "work_counts": {},
        "input_truncated": {},
        "generation": {"multi_roi": True,
                       "candidate_diversity_extra_ms": total_extra_ms},
        "roi_runs": roi_runs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    rows = read_jsonl(args.input)
    if args.limit is not None:
        rows = rows[:args.limit]
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    trace_dir = output / "trace"
    predictions = []
    for index, record in enumerate(rows):
        started = time.perf_counter()
        try:
            result = solve_frame(record, cfg, trace_dir)
            status = result["status"]
        except Exception as error:
            result = empty_result()
            result["status"] = "ERROR"
            result["error"] = repr(error)
            status = "ERROR"
        row = {"frame_key": record["frame_key"], **result}
        predictions.append(row)
        print(json.dumps({
            "completed": index + 1,
            "status": status,
            "candidates": len(row["candidates"]),
            "ms": round(1000 * (time.perf_counter() - started), 1),
        }), flush=True)
    write_jsonl(output / "predictions.jsonl", predictions)
    summary = {
        "rows": len(predictions),
        "status_counts": {},
        "empty_slots_total": sum(r["empty_slots"] for r in predictions),
        "multi_roi_frames": sum(len(r.get("roi_runs", [])) > 1 for r in predictions),
    }
    for row in predictions:
        summary["status_counts"][row["status"]] = (
            summary["status_counts"].get(row["status"], 0) + 1)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
