"""Read-only final R1/R0 paired and diagnostic summary."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.pose_speedup_v05.baseline import BASE, DATA, TIMING_IDS, read_json, read_jsonl
from .final_runner import OUT, R1_CHECKS, _write


def main():
    final = OUT / "final_r1"
    current = read_jsonl(final / "results500.jsonl")
    observations = read_jsonl(DATA / "observations.jsonl")
    truths = read_jsonl(DATA / "hidden_gt.jsonl")
    lineages = read_jsonl(DATA / "error_lineage.jsonl")
    r1 = [read_json(R1_CHECKS / "r1_quality500" / f"{i:04d}.json") for i in range(500)]
    r0 = [read_json(BASE / "pose/B" / f"{i:04d}.json") for i in range(500)]
    if any(len(rows) != 500 for rows in (current, observations, truths, lineages, r1, r0)):
        raise ValueError("Dataset length mismatch")
    groups = defaultdict(lambda: [0, 0])
    for i, row in enumerate(current):
        if row["frame_index"] != i or row["frame_key"] != observations[i]["frame_key"]:
            raise ValueError(f"Frame order mismatch: {i}")
        passed = int(row["judgment"]["top16"])
        short = min(truths[i]["scene"]["cube_bbox"][2:])
        group = "<220" if short < 220 else "220-400" if short < 400 else ">=400"
        features = {
            f"bbox_short_{group}",
            "observed_points_<=3" if sum(len(v) for v in observations[i]["observed_rois"][0]["points"].values()) <= 3 else "observed_points_>3",
            "has_missing" if any(lineages[i]["kinds"][k]["missing_indices"] for k in ("center", "vertex")) else "no_missing",
            "has_extra" if any(lineages[i]["kinds"][k]["extras"] for k in ("center", "vertex")) else "no_extra",
        }
        for feature in features:
            groups[feature][0] += passed
            groups[feature][1] += 1
    timing = list(csv.DictReader((final / "latency500_3runs.csv").open(encoding="utf-8", newline="")))
    if len(timing) != 1500:
        raise ValueError("Expected three complete 500-frame timing runs")
    each_run = {}
    for run in (1, 2, 3):
        rows = [r for r in timing if int(r["run"]) == run]
        each_run[str(run)] = {key:dict(p50_ms=float(np.quantile([float(x[key]) for x in rows],.5)),
                                   p95_ms=float(np.quantile([float(x[key]) for x in rows],.95)),
                                   max_ms=max(float(x[key]) for x in rows))
                              for key in ("total_ms", "input_ms", "select_ms", "adjust_ms")}
        each_run[str(run)]["same20_total_p95_ms"] = float(np.quantile(
            [float(x["total_ms"]) for x in rows if int(x["frame_index"]) in TIMING_IDS], .95))
    current_pass = {i for i, row in enumerate(current) if row["judgment"]["top16"]}
    r1_pass = {i for i, row in enumerate(r1) if row["judgment"]["top16"]}
    r0_pass = {i for i, row in enumerate(r0) if row["judgment"]["top16"]}
    summary = dict(quality=dict(top16=len(current_pass),top1=sum(x["judgment"]["top1"] for x in current),
                                reference_r1=len(r1_pass),reference_r0=len(r0_pass),
                                gained_vs_r1=sorted(current_pass-r1_pass),lost_vs_r1=sorted(r1_pass-current_pass),
                                gained_vs_r0=sorted(current_pass-r0_pass),lost_vs_r0=sorted(r0_pass-current_pass)),
                   selection_ids_same_r1=sum(current[i]["selection"]["template_ids"] ==
                                             r1[i]["selection"]["template_ids"] for i in range(500)),
                   groups={key:dict(passed=value[0],total=value[1]) for key,value in sorted(groups.items())},
                   timing=each_run)
    _write(final / "paired_and_grouped_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
