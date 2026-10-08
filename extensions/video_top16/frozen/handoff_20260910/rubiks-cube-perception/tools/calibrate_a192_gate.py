#!/usr/bin/env python3
"""Calibrate deterministic A192 G0 rules from val300 cached predictions.

Labels are point-level proxies only.  The output explicitly records that it is
not a pose or facelet-IoU gate unless a future evaluator supplies those labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.perception.a192_fallback_gate import rule_accept, summarize_a192_features, validate_rule
from tools.evaluate_a192_points_cpu import aggregate


def frame_proxy_safe(row: dict) -> bool:
    a = row["a192_metrics"]
    n = row["n384_metrics"]
    def combined(metrics: dict) -> dict:
        return {
            key: sum(metrics[kind][key] for kind in ("center", "vertex"))
            for key in ("ground_truth_count", "prediction_count", "correct_at_5px")
        }
    ac, nc = combined(a), combined(n)
    a_fn5 = ac["ground_truth_count"] - ac["correct_at_5px"]
    n_fn5 = nc["ground_truth_count"] - nc["correct_at_5px"]
    a_fp5 = ac["prediction_count"] - ac["correct_at_5px"]
    n_fp5 = nc["prediction_count"] - nc["correct_at_5px"]
    # Deliberately conservative proxy from the plan: no extra 5px FN/FP versus
    # n384, and the A192 frame must contain both point classes.
    return (
        a["center"]["prediction_count"] >= 1
        and a["vertex"]["prediction_count"] >= 1
        and a_fn5 <= n_fn5
        and a_fp5 <= n_fp5
        and a["center"]["ground_truth_count"] - a["center"]["correct_at_5px"] <=
            n["center"]["ground_truth_count"] - n["center"]["correct_at_5px"]
        and ac["correct_at_5px"] >= nc["correct_at_5px"]
    )


def route_metrics(rows: list[dict], accepted: list[bool]) -> dict:
    chosen = [row["a192_metrics"] if take else row["n384_metrics"] for row, take in zip(rows, accepted)]
    return aggregate(chosen)


def candidate_rules() -> list[dict]:
    rules = []
    for center_count in (1, 2, 3):
        for vertex_count in (1, 3, 4, 5, 6):
            for center_conf in (0.0, 0.25, 0.40, 0.50):
                for vertex_conf in (0.0, 0.25, 0.40, 0.50):
                    for hull in (0.0, 0.01, 0.03):
                        minimums = {
                            "center_count": center_count,
                            "vertex_count": vertex_count,
                            "center_min_confidence": center_conf,
                            "vertex_min_confidence": vertex_conf,
                            "hull_ratio": hull,
                        }
                        rules.append(validate_rule({"name": f"g0_{len(rules):05d}", "minimums": minimums}))
    return rules


def evaluate_rule(rule: dict, rows: list[dict]) -> dict:
    accepted = []
    safe = []
    features = []
    for row in rows:
        f = summarize_a192_features(row["a192_points"], row["boxes_xyxy"])
        features.append(f)
        accepted.append(rule_accept(f, rule))
        safe.append(frame_proxy_safe(row))
    metrics = route_metrics(rows, accepted)
    false_accept = sum(take and not good for take, good in zip(accepted, safe))
    false_reject = sum((not take) and good for take, good in zip(accepted, safe))
    a_accept = sum(accepted)
    timing = sum((row["timing_ms"]["a192_pipeline"] if take else row["timing_ms"]["n384_pipeline"])
                 for row, take in zip(rows, accepted)) / max(1, len(rows))
    out = {
        "rule": rule,
        "accepted": a_accept,
        "accepted_rate": a_accept / max(1, len(rows)),
        "false_accept": false_accept,
        "false_reject": false_reject,
        "false_accept_rate": false_accept / max(1, len(rows)),
        "proxy_safe": sum(safe),
        "estimated_mean_ms_from_cached_component_times": timing,
        "metrics": metrics,
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be new")
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        parser.error("rows is empty")
    evaluated = [evaluate_rule(rule, rows) for rule in candidate_rules()]
    n_metrics = aggregate([row["n384_metrics"] for row in rows])
    n_f1 = n_metrics["combined"]["f1_at_5px"]
    def conservative_key(item):
        eligible = item["false_accept_rate"] <= 0.01
        return (eligible, item["accepted"] if eligible else -item["false_accept"],
                -item["false_reject"], -len(item["rule"]["minimums"]))
    def balanced_key(item):
        f1 = item["metrics"]["combined"]["f1_at_5px"]
        eligible = item["false_accept_rate"] <= 0.01 and (n_f1 - f1) <= 0.005
        return (eligible, item["accepted"], -item["false_accept"], f1)
    def speed_key(item):
        return (item["accepted"], -item["false_accept"], -item["estimated_mean_ms_from_cached_component_times"])
    conservative = max(evaluated, key=conservative_key)
    balanced = max(evaluated, key=balanced_key)
    speed = max(evaluated, key=speed_key)
    # If no rule satisfies a quality key, force all frames to n384 rather than
    # silently selecting an unsafe rule.
    reject_all = validate_rule({"name": "reject_all", "minimums": {"center_count": 10**9}})
    if conservative["false_accept_rate"] > 0.01:
        conservative = evaluate_rule(reject_all, rows)
    if not (balanced["false_accept_rate"] <= 0.01 and
            n_f1 - balanced["metrics"]["combined"]["f1_at_5px"] <= 0.005):
        balanced = evaluate_rule(reject_all, rows)
    result = {
        "status": "COMPLETED",
        "label_status": "POINT_PROXY_ONLY",
        "proxy_definition": "A192 has both classes and no more 5px FN/FP than n384, plus no fewer combined correct_at_5px",
        "frames": len(rows),
        "n384_metrics": n_metrics,
        "gates": {
            "conservative": conservative,
            "balanced": balanced,
            "speed": speed,
        },
        "candidate_count": len(evaluated),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "label_status": result["label_status"],
                      "gates": {k: {"rule": v["rule"], "accepted": v["accepted"],
                                     "false_accept": v["false_accept"], "f1": v["metrics"]["combined"]["f1_at_5px"]}
                                for k, v in result["gates"].items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
