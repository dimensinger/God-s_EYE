"""Summarize selection equivalence and paired serial timings."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def p95(values):
    ordered = sorted(values)
    return ordered[min(len(ordered)-1, (95*len(ordered)+99)//100-1)]


def summary(path):
    counts = rows(path / "assignment_counts.csv")
    comparison = rows(path / "selection_equivalence.csv")
    assert len(counts) == len(comparison)
    assert all(row["same_template_ids"] == "True" and row["same_start_states"] == "True"
               and row["frame_key_equal"] == "True" for row in comparison)
    matches = [int(row["full_matches"] or 0) for row in counts]
    new_time = [float(row["new_total_ms"]) for row in counts]
    result = dict(frames=len(counts), exact_selection=True,
                  full_matches=dict(min=min(matches), median=sorted(matches)[len(matches)//2],
                                    p95=p95(matches), max=max(matches), mean=sum(matches)/len(matches)),
                  selection_ms=dict(median=sorted(new_time)[len(new_time)//2],
                                    p95=p95(new_time), max=max(new_time)))
    old_time = [float(row["reference_total_ms"]) for row in counts if row["reference_total_ms"]]
    if old_time:
        assert len(old_time) == len(new_time)
        result["reference_ms"] = dict(median=sorted(old_time)[len(old_time)//2],
                                      p95=p95(old_time), max=max(old_time))
        result["speedup_ratio"] = dict(median=result["reference_ms"]["median"]/result["selection_ms"]["median"],
                                        p95=result["reference_ms"]["p95"]/result["selection_ms"]["p95"])
    return result


if __name__ == "__main__":
    result = {key: summary(HERE / "runs" / key) for key in ("v2_set100", "v2_set500", "v2_set20")}
    (HERE / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
