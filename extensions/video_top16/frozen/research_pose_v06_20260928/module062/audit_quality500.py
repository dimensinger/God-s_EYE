"""Audit pose order and numeric tolerance for every frozen R1 output."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
resources = json.loads((WORK / "configs/reference.json").read_text(encoding="utf-8"))
rows_dir = WORK / "artifacts/062/quality500_rows"
out = WORK / "artifacts/062"


def pose(q: dict) -> np.ndarray:
    return np.r_[q["rvec"], q["tvec"], q["theta1_deg"], q["theta2_deg"]]


def main() -> None:
    audit = []
    with Path(resources["reference_results"]).open("r", encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            old = json.loads(line)
            new = json.loads((rows_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
            a = old["prediction"]["candidates"]
            b = new["prediction"]["candidates"]
            same_count = len(a) == len(b)
            delta = (max((float(np.max(np.abs(pose(x)-pose(y))))
                          for x, y in zip(a, b)), default=0.)
                     if same_count else float("inf"))
            remaining = list(range(len(b)))
            unordered_equal = same_count
            for x in a:
                matches = [j for j in remaining if
                           x.get("parent_index") == b[j].get("parent_index") and
                           x.get("source") == b[j].get("source") and
                           float(np.max(np.abs(pose(x)-pose(b[j])))) <= 1e-6]
                if not matches:
                    unordered_equal = False
                    break
                remaining.remove(matches[0])
            score_values = [float(x["observation_cost"]) for x in b]
            min_score_gap = (min((abs(v-u) for u, v in zip(score_values, score_values[1:])),
                             default=float("inf")))
            audit.append(dict(frame_index=i, same_frame_key=old["frame_key"] == new["frame_key"],
                              same_status=old["prediction"]["status"] == new["prediction"]["status"],
                              same_count=same_count,
                              same_parent=(same_count and all(x.get("parent_index") == y.get("parent_index")
                                                         for x, y in zip(a, b))),
                              same_source=(same_count and all(x.get("source") == y.get("source")
                                                         for x, y in zip(a, b))),
                              max_pose_delta=delta,
                              unordered_equal=unordered_equal,
                              min_score_gap=min_score_gap,
                              old_top1=bool(old["judgment"]["top1"]),
                              new_top1=bool(new["judgment"]["top1"]),
                              same_pass=old["judgment"]["top16"] == new["judgment"]["top16"]))
    if len(audit) != 500:
        raise ValueError(f"Expected 500 rows; got {len(audit)}")
    with (out / "output_diff500.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    summary = dict(n=500, frame_keys_equal=sum(x["same_frame_key"] for x in audit),
                   status_equal=sum(x["same_status"] for x in audit),
                   count_equal=sum(x["same_count"] for x in audit),
                   parent_equal=sum(x["same_parent"] for x in audit),
                   source_equal=sum(x["same_source"] for x in audit),
                   pass_equal=sum(x["same_pass"] for x in audit),
                   old_top1=sum(x["old_top1"] for x in audit),
                   new_top1=sum(x["new_top1"] for x in audit),
                   top1_equal=sum(x["old_top1"] == x["new_top1"] for x in audit),
                   changed_top1_frames=[x["frame_index"] for x in audit
                                        if x["old_top1"] != x["new_top1"]],
                   pose_within_1e6=sum(x["max_pose_delta"] <= 1e-6 for x in audit),
                   unordered_equal=sum(x["unordered_equal"] for x in audit),
                   max_pose_delta=max(x["max_pose_delta"] for x in audit),
                   differing_frames=[x["frame_index"] for x in audit
                                     if not (x["same_frame_key"] and x["same_status"] and
                                             x["same_count"] and x["same_parent"] and
                                             x["same_source"] and x["same_pass"] and
                                             x["max_pose_delta"] <= 1e-6)])
    (out / "output_diff500_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
