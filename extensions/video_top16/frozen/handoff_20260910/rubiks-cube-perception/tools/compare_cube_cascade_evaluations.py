#!/usr/bin/env python3
"""Strict paired comparison of two complete 412-frame cascade evaluations.

Only development vision component quality is compared. This cannot accept a
pose, a facelet, a deployment, or a notebook latency target.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


COUNT = 412
KINDS = ("center", "vertex")
SCHEMA = "cube-predicted-roi-cascade-development-v1"
POLICY = "maximum-cardinality same-kind matching independently at 2/5px; EPE/FP/FN at20px; allGT retained"
CONFIG_KEYS = ("locator_size", "roi_size", "margin", "confidence", "locator_confidence",
               "locator_class", "segmentation_class", "point_dedupe_px")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition: bool, message: str):
    if not condition:
        raise ValueError(message)


def valid_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def read_evaluation(directory: Path) -> tuple[dict, dict[str, dict]]:
    summary_path, frames_path = directory / "summary.json", directory / "frames.jsonl"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    require(summary.get("schema_version") == SCHEMA and summary.get("status") == "COMPLETED", "evaluation schema/status mismatch")
    require(summary.get("quality_scope") == "REAL_DEVELOPMENT_VISION_COMPONENTS_ONLY", "component scope missing")
    require(summary.get("gt_used_for_crop_selection") is False, "GT crop selection forbidden")
    require(summary.get("point_matching_policy") == POLICY, "point matching policy mismatch")
    require(summary.get("facelet_acceptance") == "NOT_EVALUATED_NO_INDEPENDENT_FACELET_GT", "unexpected facelet claim")
    require(summary.get("frames_sha256") == sha256(frames_path), "frames SHA-256 mismatch")
    coverage = summary["coverage"]
    require(coverage.get("scope") == "FULL_DEVELOPMENT_AS_DECLARED_BY_UNIFIED_MANIFEST", "partial development evaluation forbidden")
    require(coverage.get("evaluated_count") == coverage.get("development_manifest_count") == COUNT,
            "comparison requires exactly all 412 development frames")
    require(coverage.get("train_development_video_overlap") == 0 and coverage.get("train_manifest_count", 0) > 0,
            "group-disjoint unified manifest coverage required")
    require(coverage.get("independent_blind_test") is False, "unexpected blind-test claim")
    require(valid_hash(summary.get("manifest", {}).get("sha256")), "source manifest hash missing")
    for role in ("locator", "points", "segmentation"):
        require(valid_hash(summary.get("models", {}).get(role, {}).get("sha256")), f"{role} hash missing")
    for key in CONFIG_KEYS:
        value = summary.get("configuration", {}).get(key)
        require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value), f"invalid configuration {key}")
    mapping = summary["configuration"].get("point_class_map")
    try:
        pairs = [part.split(":") for part in mapping.split(",")]
        converted = {int(k): v for k, v in pairs}
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("invalid explicit point class mapping") from error
    require(len(pairs) == len(converted) == 2 and converted in ({0: "center", 1: "vertex"}, {1: "center", 2: "vertex"}),
            "only explicit new two-class or legacy three-class point mapping is supported")
    rows = [json.loads(line) for line in frames_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [str(r["sample_id"]) for r in rows]
    require(len(rows) == COUNT and len(set(ids)) == COUNT, "412 unique frame IDs required")
    for row in rows:
        require(row.get("facelet_acceptance") == "NOT_EVALUATED", "unexpected per-frame facelet claim")
        require(row.get("mask_metrics", {}).get("status") == "OK", "every frame must have scorable real mask GT")
        for kind in KINDS:
            p = row["point_metrics"][kind]
            for key in ("ground_truth_count", "prediction_count", "matched_count", "false_negative_count", "false_positive_count", "correct_at_2px", "correct_at_5px"):
                require(isinstance(p.get(key), int) and p[key] >= 0, f"invalid point count {key}")
            require(p["matched_count"] + p["false_negative_count"] == p["ground_truth_count"] and
                    p["matched_count"] + p["false_positive_count"] == p["prediction_count"], "point denominators inconsistent")
            require(0 <= p["correct_at_2px"] <= p["correct_at_5px"] <= p["matched_count"], "PCK counts inconsistent")
            require(len(p["matches"]) == p["matched_count"] and all(math.isfinite(m["distance_px"]) and 0 <= m["distance_px"] <= 20 for m in p["matches"]),
                    "matched EPE records inconsistent")
        mask = row["mask_metrics"]
        require(0 <= mask["intersection_px"] <= min(mask["gt_positive_px"], mask["prediction_positive_px"]), "mask intersection invalid")
        require(mask["union_px"] == mask["gt_positive_px"] + mask["prediction_positive_px"] - mask["intersection_px"] > 0, "mask union inconsistent")
        require(math.isclose(mask["iou"], mask["intersection_px"] / mask["union_px"], abs_tol=1e-12), "mask IoU inconsistent")
    return summary, dict(zip(ids, rows))


def percentile(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p / 100
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def point_summary(rows: Sequence[Mapping], kinds=KINDS) -> dict:
    items = [r["point_metrics"][k] for r in rows for k in kinds]
    counts = {k: sum(p[k] for p in items) for k in ("ground_truth_count", "prediction_count", "matched_count", "false_negative_count", "false_positive_count", "correct_at_2px", "correct_at_5px")}
    errors = [m["distance_px"] for p in items for m in p["matches"]]
    for threshold in (2, 5):
        counts[f"pck_at_{threshold}px"] = counts[f"correct_at_{threshold}px"] / counts["ground_truth_count"] if counts["ground_truth_count"] else None
    counts["matched_epe_px"] = {"mean": sum(errors) / len(errors) if errors else None, "p50": percentile(errors, 50), "p95": percentile(errors, 95), "max": max(errors) if errors else None}
    return counts


def mask_summary(rows: Sequence[Mapping]) -> dict:
    masks = [r["mask_metrics"] for r in rows]
    return {"micro_union_iou": sum(m["intersection_px"] for m in masks) / sum(m["union_px"] for m in masks),
            "empty_prediction_frame_count": sum(m["prediction_positive_px"] == 0 for m in masks),
            "mean_frame_iou": sum(m["iou"] for m in masks) / len(masks)}


def delta(new: Mapping, baseline: Mapping) -> dict:
    return {k: delta(v, baseline[k]) if isinstance(v, dict) else (v - baseline[k] if v is not None and baseline[k] is not None else None) for k, v in new.items()}


def compare(new_dir: Path, baseline_dir: Path) -> dict:
    new, new_rows = read_evaluation(new_dir)
    baseline, old_rows = read_evaluation(baseline_dir)
    require(new["manifest"]["sha256"] == baseline["manifest"]["sha256"], "source manifest hashes differ")
    require(new["models"]["locator"]["sha256"] == baseline["models"]["locator"]["sha256"], "locator hashes differ")
    require(set(new_rows) == set(old_rows), "development frame IDs differ")
    for key in CONFIG_KEYS:
        require(new["configuration"][key] == baseline["configuration"][key], f"incompatible configuration: {key}")
    paired = []
    directions = {k: {"improved": 0, "worsened": 0, "unchanged": 0, "unscorable": 0} for k in
                  ("pck_at_2px", "pck_at_5px", "false_positive_count", "false_negative_count", "mask_iou")}
    for sid in sorted(new_rows):
        a, b = new_rows[sid], old_rows[sid]
        require(a.get("video_id") == b.get("video_id") and a.get("video_id") not in (None, ""), f"video identity differs: {sid}")
        require(all(a["point_metrics"][k]["ground_truth_count"] == b["point_metrics"][k]["ground_truth_count"] for k in KINDS), f"GT point counts differ: {sid}")
        require(a["mask_metrics"]["gt_positive_px"] == b["mask_metrics"]["gt_positive_px"], f"GT mask area differs: {sid}")
        require(a["locator"] == b["locator"], f"locator results differ: {sid}")
        ac = [(r["crop_id"], r["roi_xyxy"]) for r in a["predicted_rois"]]
        bc = [(r["crop_id"], r["roi_xyxy"]) for r in b["predicted_rois"]]
        require(ac == bc, f"actual predicted crops differ: {sid}")
        ap, bp = point_summary([a]), point_summary([b])
        values_a = {k: ap[k] for k in directions if k != "mask_iou"}
        values_b = {k: bp[k] for k in directions if k != "mask_iou"}
        values_a["mask_iou"], values_b["mask_iou"] = a["mask_metrics"]["iou"], b["mask_metrics"]["iou"]
        change = {}
        for key in directions:
            x, y = values_a[key], values_b[key]
            if x is None or y is None:
                label, d = "unscorable", None
            else:
                d = x - y
                improvement = d if key in ("pck_at_2px", "pck_at_5px", "mask_iou") else -d
                label = "unchanged" if math.isclose(d, 0, abs_tol=1e-12) else "improved" if improvement > 0 else "worsened"
            directions[key][label] += 1
            change[key] = {"new": x, "baseline": y, "delta_new_minus_baseline": d, "direction": label}
        paired.append({"sample_id": sid, "video_id": a["video_id"], "changes": change})
    fresh, old = list(new_rows.values()), list(old_rows.values())
    new_points = {"combined": point_summary(fresh), **{k: point_summary(fresh, (k,)) for k in KINDS}}
    old_points = {"combined": point_summary(old), **{k: point_summary(old, (k,)) for k in KINDS}}
    new_mask, old_mask = mask_summary(fresh), mask_summary(old)
    # Check source aggregates rather than silently comparing a stale summary.
    for summary, points, masks in ((new, new_points, new_mask), (baseline, old_points, old_mask)):
        for kind, computed in points.items():
            declared = summary["metrics"]["points"][kind]
            for key, value in computed.items():
                if key == "matched_epe_px":
                    declared_epe = declared[key] or {x: None for x in value}
                    require(all((v is None and declared_epe.get(k) is None) or
                                (v is not None and declared_epe.get(k) is not None and math.isclose(v, declared_epe[k], abs_tol=1e-10)) for k, v in value.items()), "summary EPE differs from frames")
                else:
                    require(value == declared[key], f"summary point metric differs from frames: {kind}/{key}")
        require(math.isclose(masks["micro_union_iou"], summary["metrics"]["mask"]["micro_union_iou"], abs_tol=1e-12) and
                masks["empty_prediction_frame_count"] == summary["metrics"]["mask"]["empty_prediction_frame_count"], "summary mask metrics differ from frames")
    return {"schema_version": "cube-cascade-paired-comparison-v1", "status": "COMPATIBLE_COMPONENT_COMPARISON",
            "quality_scope": "REAL_DEVELOPMENT_VISION_COMPONENTS_ONLY", "evaluated_frame_count": COUNT,
            "facelet_acceptance": "NOT_EVALUATED_NO_INDEPENDENT_FACELET_GT", "notebook_latency_acceptance": "NOT_EVALUATED",
            "independent_blind_test": False, "source_manifest_sha256": new["manifest"]["sha256"],
            "shared_locator_sha256": new["models"]["locator"]["sha256"], "shared_configuration": {k: new["configuration"][k] for k in CONFIG_KEYS},
            "models": {"new": new["models"], "baseline": baseline["models"]},
            "point_class_maps": {"new": new["configuration"]["point_class_map"], "baseline": baseline["configuration"]["point_class_map"]},
            "inputs": {"new": {"directory": str(new_dir.resolve()), "summary_sha256": sha256(new_dir / "summary.json"), "frames_sha256": new["frames_sha256"]},
                       "baseline": {"directory": str(baseline_dir.resolve()), "summary_sha256": sha256(baseline_dir / "summary.json"), "frames_sha256": baseline["frames_sha256"]}},
            "points": {"new": new_points, "baseline": old_points, "delta_new_minus_baseline": delta(new_points, old_points)},
            "mask": {"new": new_mask, "baseline": old_mask, "delta_new_minus_baseline": delta(new_mask, old_mask)},
            "paired_frame_directions": directions, "paired_frames": paired,
            "interpretation": "PCK/IoU higher is better; FP/FN lower is better. EPE is conditional on matched points and cannot hide misses. Component comparison cannot establish per-facelet correctness."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, required=True, help="New-model evaluation directory")
    parser.add_argument("--baseline", type=Path, required=True, help="Original-model evaluation directory")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file; existing files are never replaced")
    args = parser.parse_args(argv)
    try:
        result = compare(args.new, args.baseline)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f"INCOMPATIBLE_OR_INVALID_EVALUATION: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "evaluated_frame_count": COUNT,
                      "point_changes": result["points"]["delta_new_minus_baseline"]["combined"],
                      "mask_changes": result["mask"]["delta_new_minus_baseline"],
                      "paired_frame_directions": result["paired_frame_directions"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
