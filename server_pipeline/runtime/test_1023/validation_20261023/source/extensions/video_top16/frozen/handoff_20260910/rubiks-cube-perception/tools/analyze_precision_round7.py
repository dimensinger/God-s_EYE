"""P1 error audit for precision round 7.

This tool is offline-only.  It never changes candidates, calls a solver, or
feeds GT information to an online route.  It reports candidate coverage,
error cohorts, and an explicitly optimistic union upper bound for the already
implemented round6 correction.  The union bound is allowed to retain both the
old and corrected location for one candidate, so it is not a deployable
strategy and must never be called an achieved score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


KINDS = ("center", "vertex")
THRESHOLDS = (2.0, 5.0, 12.0, 20.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def xy(point: dict[str, Any], *keys: str) -> tuple[float, float]:
    for key in keys:
        if key in point:
            value = point[key]
            if len(value) != 2 or not all(math.isfinite(float(v)) for v in value):
                raise ValueError(f"invalid coordinate in {key}: {value!r}")
            return float(value[0]), float(value[1])
    raise ValueError(f"missing coordinate keys {keys!r}: {point!r}")


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def maximum_cardinality(gt: list[tuple[float, float]], pred: list[tuple[float, float]], radius: float) -> int:
    """Deterministic maximum-cardinality bipartite matching under a radius."""
    edges = [[j for j, p in enumerate(pred) if distance(g, p) <= radius] for g in gt]
    owner = [-1] * len(pred)

    def visit(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if owner[j] < 0 or visit(owner[j], seen):
                owner[j] = i
                return True
        return False

    return sum(visit(i, set()) for i in range(len(gt)))


def nearest_distance(point: tuple[float, float], gt: list[tuple[float, float]]) -> float | None:
    return min((distance(point, q) for q in gt), default=None)


def cohort(value: float | None) -> str:
    if value is None:
        return "no_same_kind_gt"
    if value <= 2:
        return "0_to_2"
    if value <= 5:
        return "2_to_5"
    if value <= 12:
        return "5_to_12"
    if value <= 20:
        return "12_to_20"
    return "over_20"


def summarise_matching(gt_by_kind: dict[str, list[tuple[float, float]]],
                       predictions: list[dict[str, Any]], radius: float = 20.0) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for kind in KINDS:
        points = [xy(p, "xy_full", "xy") for p in predictions if p.get("kind") == kind]
        gt = gt_by_kind[kind]
        output[kind] = {
            "gt_count": len(gt),
            "prediction_count": len(points),
            "matched_at_20px": maximum_cardinality(gt, points, radius),
            "correct_at_2px": maximum_cardinality(gt, points, 2.0),
            "correct_at_5px": maximum_cardinality(gt, points, 5.0),
        }
    output["combined"] = {
        "gt_count": sum(v["gt_count"] for v in output.values()),
        "prediction_count": sum(v["prediction_count"] for v in output.values()),
        "matched_at_20px": sum(v["matched_at_20px"] for v in output.values()),
        "correct_at_2px": sum(v["correct_at_2px"] for v in output.values()),
        "correct_at_5px": sum(v["correct_at_5px"] for v in output.values()),
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path,
                        default=Path("artifacts/vision_cpu/context_point_refiner_round6/trained_epoch9_eval/full412/conf25.jsonl"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("external/evaluation_dev_full412/evaluation_manifest.jsonl"))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/precision_round7/p1/run_001"))
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.freeze_only == args.execute:
        raise SystemExit("choose exactly one of --freeze-only or --execute")
    if not args.frames.is_file() or not args.manifest.is_file():
        raise SystemExit("frames and manifest must exist")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "schema": "precision-round7-p1-v1",
        "frames_sha256": sha256(args.frames),
        "manifest_sha256": sha256(args.manifest),
        "thresholds_px": list(THRESHOLDS),
        "matching": "maximum-cardinality same-kind matching; GT never selects an online candidate",
        "oracle_bound": "union of baseline and corrected positions; optimistic diagnostic only",
        "development_scope": "D_dev412 already exposed to legacy teacher and prior development",
    }
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        if old != protocol:
            raise SystemExit("protocol exists with different inputs; use a new run directory")
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if args.freeze_only:
        print(json.dumps({"status": "PREREGISTERED", "protocol_sha256": sha256(protocol_path)}, indent=2))
        return

    annotations = {r["sample_id"]: r for r in read_jsonl(args.manifest)}
    frame_rows = read_jsonl(args.frames)
    if set(annotations) != {r["sample_id"] for r in frame_rows}:
        raise SystemExit("sample IDs do not match exactly")
    totals = Counter()
    cohorts = Counter()
    coverage = {kind: Counter() for kind in KINDS}
    baseline_total = Counter()
    refined_total = Counter()
    union_total = Counter()
    paired = Counter()
    frame_results: list[dict[str, Any]] = []

    for row in frame_rows:
        ann = annotations[row["sample_id"]]
        gt_by_kind = {kind: [tuple(map(float, p["xy_original_px"])) for p in ann.get("points", []) if p["kind"] == kind]
                      for kind in KINDS}
        baseline = [p for p in row.get("baseline_points", []) if float(p.get("confidence", 0.0)) > 0.25]
        refined = [p for p in row.get("predicted_points", []) if float(p.get("confidence", 0.0)) > 0.25]
        union = baseline + [dict(p, _union_copy=True) for p in refined]
        bm = summarise_matching(gt_by_kind, baseline)
        rm = summarise_matching(gt_by_kind, refined)
        um = summarise_matching(gt_by_kind, union)
        for metric, dest in ((bm, baseline_total), (rm, refined_total), (um, union_total)):
            for key in ("center", "vertex", "combined"):
                for field in ("gt_count", "prediction_count", "matched_at_20px", "correct_at_2px", "correct_at_5px"):
                    dest[f"{key}.{field}"] += metric[key][field]
        for kind in KINDS:
            gt = gt_by_kind[kind]
            for point in baseline:
                if point.get("kind") != kind:
                    continue
                d = nearest_distance(xy(point, "xy_full", "xy"), gt)
                cohorts[f"candidate.{kind}.{cohort(d)}"] += 1
            for threshold in (2.0, 5.0, 12.0, 20.0):
                coverage[kind][f"gt_with_candidate_{threshold:g}px"] += sum(
                    nearest_distance(g, [xy(p, "xy_full", "xy") for p in baseline if p.get("kind") == kind]) is not None and
                    nearest_distance(g, [xy(p, "xy_full", "xy") for p in baseline if p.get("kind") == kind]) <= threshold
                    for g in gt)
            paired[f"{kind}.baseline_correct_at_2px"] += bm[kind]["correct_at_2px"]
            paired[f"{kind}.refined_correct_at_2px"] += rm[kind]["correct_at_2px"]
            paired[f"{kind}.union_upper_bound_at_2px"] += um[kind]["correct_at_2px"]
            paired[f"{kind}.baseline_correct_at_5px"] += bm[kind]["correct_at_5px"]
            paired[f"{kind}.refined_correct_at_5px"] += rm[kind]["correct_at_5px"]
            paired[f"{kind}.union_upper_bound_at_5px"] += um[kind]["correct_at_5px"]
        frame_results.append({"sample_id": row["sample_id"], "baseline": bm, "refined": rm, "union_upper_bound": um})
        totals["frames"] += 1

    summary = {
        "schema": "precision-round7-p1-summary-v1",
        "status": "CANDIDATE_DIAGNOSTICS_COMPLETE_P1_REVIEW_PENDING",
        "protocol_sha256": sha256(protocol_path),
        "frames": dict(totals),
        "baseline_totals": dict(baseline_total),
        "refined_totals": dict(refined_total),
        "optimistic_union_upper_bound_totals": dict(union_total),
        "paired_counts": dict(paired),
        "coverage": {kind: dict(value) for kind, value in coverage.items()},
        "candidate_error_cohorts": dict(cohorts),
        "interpretation": {
            "union_bound": "not deployable: it retains both old and corrected positions and therefore may duplicate candidates",
            "coverage": "GT points without a same-kind baseline candidate inside the stated radius are uncovered at that radius. This does not prove that candidate motion or a new detector cannot recover them; coverage is not one-to-one matching.",
            "pck": "development proxy only; no facelet IoU or physical identity claim",
            "candidate_side_unmatched": "no_same_kind_gt means the frame has no GT of this kind at any distance. over_20 separately counts predictions farther than 20 px from existing same-kind GT. Neither counts missed GT.",
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output / "frames.jsonl").write_text("\n".join(json.dumps(r) for r in frame_results) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
