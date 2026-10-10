#!/usr/bin/env python3
"""Apply frozen val300 A192 gate rules to a separate cached report set."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.perception.a192_fallback_gate import rule_accept, summarize_a192_features, validate_rule
from tools.evaluate_a192_points_cpu import aggregate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be new")
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    gates = json.loads(args.gates.read_text(encoding="utf-8"))["gates"]
    report = {"status": "COMPLETED", "label_status": "POINT_PROXY_ONLY", "frames": len(rows), "gates": {}}
    all_rows = []
    for name, entry in gates.items():
        rule = validate_rule(entry["rule"])
        accepted = []
        route_rows = []
        for row in rows:
            features = summarize_a192_features(row["a192_points"], row["boxes_xyxy"])
            use_a = rule_accept(features, rule)
            accepted.append(use_a)
            route_rows.append({
                "sample_id": row["sample_id"],
                "gate": name,
                "route": "a192" if use_a else "n384",
                "features": features,
                "a192_metrics": row["a192_metrics"],
                "n384_metrics": row["n384_metrics"],
                "timing_ms": row["timing_ms"],
            })
        chosen = [row["a192_metrics"] if use_a else row["n384_metrics"] for row, use_a in zip(rows, accepted)]
        route_metrics = aggregate(chosen)
        estimated_ms = sum((row["timing_ms"]["a192_pipeline"] if use_a else row["timing_ms"]["n384_pipeline"])
                           for row, use_a in zip(rows, accepted)) / max(1, len(rows))
        report["gates"][name] = {
            "rule": rule,
            "a192_accept_count": sum(accepted),
            "a192_accept_rate": sum(accepted) / max(1, len(rows)),
            "n384_fallback_count": len(rows) - sum(accepted),
            "route_metrics": route_metrics,
            "estimated_mean_ms_from_cached_component_times": estimated_ms,
            "g1_status": "NOT_AVAILABLE_IN_POINT_CACHE",
        }
        all_rows.extend(route_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output.with_suffix(".rows.jsonl")).write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in all_rows), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
