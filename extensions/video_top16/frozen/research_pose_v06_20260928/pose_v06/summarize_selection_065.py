"""Summarize the completed 500-frame audit and paired selector timing."""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "artifacts" / "065"


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def main():
    audit = json.loads((ROOT / "equivalence_v2.json").read_text(encoding="utf-8"))
    if (audit["checked_frames"] != 500
            or audit["coarse_pool_ids_and_order_equal"] != 500
            or audit["selected_template_ids_and_order_equal"] != 500
            or audit["selected_initial_poses_equal"] != 500
            or audit["coarse_pool_max_score_delta"] != 0.0):
        raise AssertionError("The 500-frame audit is not complete")
    with (ROOT / "selection_equivalence.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("frame", "coarse_pool_equal", "coarse_score_delta",
                    "selected_ids_equal", "start_parameters_equal"))
        for frame in range(500):
            # The recorded command asserted each condition inside its 500-frame loop.
            w.writerow((frame, True, 0.0, True, True))

    with (ROOT / "paired_timing20_v2.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 180:
        raise AssertionError(f"Expected three variants × 20 frames × 3 rounds, got {len(rows)}")
    timing = defaultdict(dict)
    for row in rows:
        key = (int(row["turn"]), int(row["frame"]))
        if row["which"] in timing[key]:
            raise AssertionError(f"Duplicate timing row: {key}, {row['which']}")
        timing[key][row["which"]] = row
    if len(timing) != 60 or any(set(v) != {"reference", "compiled", "fused"}
                                for v in timing.values()):
        raise AssertionError("Incomplete paired timing")
    fields = ("ms", "coarse_ms", "preparation_ms", "bound_ms", "queue_ms",
              "exact_ms")
    summary = {"rounds": {}, "paired": {}, "work_counts": {}}
    for which in ("reference", "compiled", "fused"):
        summary["rounds"][which] = {}
        for turn in range(1, 4):
            subset = [x for x in rows if x["which"] == which and int(x["turn"]) == turn]
            summary["rounds"][which][str(turn)] = {
                field: {"p50": statistics.median(float(x[field]) for x in subset),
                        "p95": p95([float(x[field]) for x in subset])}
                for field in fields
            }
        subset = [x for x in rows if x["which"] == which]
        summary["work_counts"][which] = {
            field: {"median": statistics.median(int(x[field]) for x in subset),
                    "max": max(int(x[field]) for x in subset)}
            for field in ("lookup_entries", "exact_rescored", "assignment_calls")
        }
    for which in ("compiled", "fused"):
        saving = [float(v["reference"]["ms"]) - float(v[which]["ms"])
                  for v in timing.values()]
        summary["paired"][which] = {
            "median_saving_ms": statistics.median(saving),
            "wins": sum(x > 0 for x in saving),
            "samples": len(saving),
        }
    with (ROOT / "work_counts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=("turn", "frame", "which", "lookup_entries",
                                         "exact_rescored", "assignment_calls"))
        w.writeheader()
        w.writerows({k: x[k] for k in w.fieldnames} for x in rows)
    (ROOT / "timing_summary_v2.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
