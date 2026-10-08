"""Rejudge the frozen 512-frame candidate pool with continuous polygon IoU.

This evaluator does not rasterize facelets.  Areas and intersections are
measured from the float64 projected polygons produced by facelet_geometry.
Both the original small evaluation budget and every saved Top-16 candidate are
reported, without rerunning or changing the solver.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np

from core.metrics.facelet_geometry import polygon_regions_iou
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.geometry_metric import candidate_geometry_state
from tools.top64_uniform_error.recall_v2.iou_layer import (
    GRAZING_EPSILON,
    GRAZING_LIMIT_DEG,
    IOU_THRESHOLD,
    matching_from_iou,
    render_prediction,
)


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/pose_joint_error_v1/20260922_run001"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def prepare_continuous_gt(scene):
    rendered = scene.gt_render
    if rendered.status.value != "OK":
        raise ValueError(f"GT render failed: {rendered.status.value}")
    eval_ids = [
        physical_id
        for physical_id in rendered.visible_physical_ids
        if rendered.regions_by_physical_id[physical_id].area_px2 > 0.0
        and rendered.regions_by_physical_id[physical_id].view_angle_deg
        < GRAZING_LIMIT_DEG - GRAZING_EPSILON
    ]
    grazing_ids = [
        physical_id
        for physical_id in rendered.visible_physical_ids
        if physical_id not in eval_ids
    ]
    return rendered, eval_ids, grazing_ids


def score_continuous(scene, candidate: dict, prepared) -> dict:
    gt_render, gt_ids, _ = prepared
    if not gt_ids:
        return {"pass": False, "reason": "NO_EVALUABLE_GT", "pairs": []}
    if not candidate_geometry_state(candidate, scene.K)["valid"]:
        return {"pass": False, "reason": "INVALID_CANDIDATE", "pairs": []}
    _, prediction = render_prediction(scene, candidate, scale=1)
    if prediction is None or prediction.status.value != "OK":
        return {"pass": False, "reason": "RENDER_FAILED", "pairs": []}

    pred_ids = list(prediction.visible_physical_ids)
    matrix = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
    indeterminate = 0
    for row, gt_id in enumerate(gt_ids):
        gt_region = gt_render.regions_by_physical_id[gt_id]
        for column, pred_id in enumerate(pred_ids):
            measurement = polygon_regions_iou(
                gt_region, prediction.regions_by_physical_id[pred_id]
            )
            if measurement.iou is None:
                indeterminate += 1
                continue
            matrix[row, column] = measurement.iou

    result = matching_from_iou(matrix, gt_ids, pred_ids)
    result["reason"] = "OK" if not indeterminate else "NUMERIC_INDETERMINATE_PAIRS"
    result["indeterminate_pairs"] = indeterminate
    result["evaluated_gt_count"] = len(gt_ids)
    result["visible_prediction_count"] = len(pred_ids)
    return result


def evaluate_frame(task):
    old, gt, prediction = task
    cv2.setNumThreads(1)
    scene = scene_from_gt(gt["scene"])
    prepared = prepare_continuous_gt(scene)
    candidates = prediction.get("candidates", [])[:16]
    by_id = {candidate["candidate_id"]: candidate for candidate in candidates}

    budget_ids = list(old["white_model"]["budget_candidate_ids"])
    scored = []
    first_hit_rank = None
    first_hit_id = None
    for candidate in candidates:
        # Once Top-16 membership is proved, only finish any still-unchecked
        # candidates needed for the paired old-budget comparison.
        if first_hit_rank is not None and candidate["candidate_id"] not in budget_ids:
            continue
        score = score_continuous(scene, candidate, prepared)
        scored.append(
            {
                "candidate_id": candidate["candidate_id"],
                "rank": int(candidate["rank"]),
                "pass": bool(score["pass"]),
                "min_iou": score.get("min_iou"),
                "reason": score["reason"],
                "pairs": score["pairs"],
                "evaluated_gt_count": score.get("evaluated_gt_count", 0),
                "visible_prediction_count": score.get("visible_prediction_count", 0),
                "indeterminate_pairs": score.get("indeterminate_pairs", 0),
            }
        )
        if score["pass"] and first_hit_rank is None:
            first_hit_rank = int(candidate["rank"])
            first_hit_id = candidate["candidate_id"]

    budget_hit_ids = [
        row["candidate_id"]
        for row in scored
        if row["candidate_id"] in budget_ids and row["pass"]
    ]
    return {
        "frame_key": old["frame_key"],
        "old_pixel_hit": old["state"] == "VERIFIED_HIT",
        "continuous_budget_hit": bool(budget_hit_ids),
        "continuous_top16_hit": first_hit_rank is not None,
        "first_hit_rank": first_hit_rank,
        "first_hit_candidate_id": first_hit_id,
        "budget_hit_candidate_ids": budget_hit_ids,
        "budget_candidate_ids": budget_ids,
        "eval_ids": prepared[1],
        "grazing_ids": prepared[2],
        "candidate_count": len(candidates),
        "candidates": scored,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=RUN / "p6/judge_continuous_iou_all16_v1",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    old_rows = read_jsonl(RUN / "p6/judge_B0_J_empirical_v1/rows.jsonl")
    gt_rows = {
        row["frame_key"]: row
        for row in read_jsonl(
            RUN / "p2/confirmation/J_empirical_v1/hidden_gt.jsonl"
        )
    }
    predictions = {
        row["frame_key"]: row
        for row in read_jsonl(RUN / "p6/solve_B0/predictions.jsonl")
    }
    if not (len(old_rows) == len(gt_rows) == len(predictions) == 512):
        raise ValueError("Expected exactly 512 aligned frames")
    tasks = [
        (row, gt_rows[row["frame_key"]], predictions[row["frame_key"]])
        for row in old_rows
    ]

    rows = []
    start = time.perf_counter()

    def write_status(state: str):
        payload = {
            "state": state,
            "completed": len(rows),
            "expected": 512,
            "continuous_budget_hits": sum(r["continuous_budget_hit"] for r in rows),
            "continuous_top16_hits": sum(r["continuous_top16_hit"] for r in rows),
        }
        (args.output / "status.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    write_status("RUNNING")
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool, (
            args.output / "rows.jsonl"
        ).open("x", encoding="utf-8") as stream:
            for row in pool.map(evaluate_frame, tasks, chunksize=1):
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                if len(rows) % 16 == 0:
                    write_status("RUNNING")
                    print(
                        json.dumps(
                            {
                                "done": len(rows),
                                "budget_hits": sum(
                                    r["continuous_budget_hit"] for r in rows
                                ),
                                "top16_hits": sum(
                                    r["continuous_top16_hit"] for r in rows
                                ),
                                "elapsed_s": round(time.perf_counter() - start, 1),
                            }
                        ),
                        flush=True,
                    )

        total = len(rows)
        old_hits = sum(r["old_pixel_hit"] for r in rows)
        budget_hits = sum(r["continuous_budget_hit"] for r in rows)
        top16_hits = sum(r["continuous_top16_hit"] for r in rows)
        candidate_counts = [r["candidate_count"] for r in rows]
        rank_histogram = {}
        for row in rows:
            rank = row["first_hit_rank"]
            if rank is not None:
                rank_histogram[str(rank)] = rank_histogram.get(str(rank), 0) + 1
        summary = {
            "total": total,
            "old_native_pixel_hits": old_hits,
            "old_native_pixel_rate": old_hits / total,
            "continuous_same_budget_hits": budget_hits,
            "continuous_same_budget_rate": budget_hits / total,
            "continuous_top16_hits": top16_hits,
            "continuous_top16_rate": top16_hits / total,
            "new_budget_hits_vs_old": [
                r["frame_key"]
                for r in rows
                if r["continuous_budget_hit"] and not r["old_pixel_hit"]
            ],
            "lost_budget_hits_vs_old": [
                r["frame_key"]
                for r in rows
                if r["old_pixel_hit"] and not r["continuous_budget_hit"]
            ],
            "top16_failures": [
                r["frame_key"] for r in rows if not r["continuous_top16_hit"]
            ],
            "zero_candidate_frames": [
                r["frame_key"] for r in rows if r["candidate_count"] == 0
            ],
            "candidate_count_min": min(candidate_counts),
            "candidate_count_max": max(candidate_counts),
            "first_hit_rank_histogram": rank_histogram,
            "elapsed_s": time.perf_counter() - start,
            "area_method": (
                "float64 continuous projected facelet-shell polygons; analytic "
                "convex intersection and union; no vertex rounding or pixel counting"
            ),
            "matching": (
                "anonymous one-to-one assignment maximizing count of IoU>0.75, "
                "then total IoU; every non-grazing GT facelet must be strictly >0.75"
            ),
            "grazing_rule": "GT view angle >=80 degrees is excluded",
            "candidate_source": "frozen saved candidates; solver not rerun",
        }
        (args.output / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        write_status("COMPLETE")
        print(json.dumps(summary), flush=True)
    except BaseException:
        write_status("FAILED")
        raise


if __name__ == "__main__":
    main()
