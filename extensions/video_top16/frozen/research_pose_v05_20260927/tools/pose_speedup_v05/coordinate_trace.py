"""Compare stored reference and transformed traces for the two known failures."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .baseline import BASE

OUT = Path(__file__).resolve().parents[2] / "artifacts/v0.5.1/run001"


def first_difference(left, right):
    for field in ("reason", "initial_support", "support", "correspondence_updates", "optimizer_steps", "residual_calls", "full_surface_checks"):
        if left.get(field) != right.get(field):
            return field, left.get(field), right.get(field)
    for field in ("initial", "score", "initial_mean_error_px", "final_mean_error_px"):
        if left.get(field) != right.get(field):
            return field, left.get(field), right.get(field)
    for field in ("initial_support", "final_support", "optimizer_steps", "residual_calls", "initial_cost", "final_cost"):
        if left.get("coarse", {}).get(field) != right.get("coarse", {}).get(field):
            return "coarse." + field, left.get("coarse", {}).get(field), right.get("coarse", {}).get(field)
    return "same", None, None


def main():
    rows = []
    for i in (180, 403):
        reference = json.loads((BASE / "pose/B" / f"{i:04d}.json").read_text(encoding="utf-8"))
        transformed = json.loads((BASE / "resolution" / f"{i:04d}.json").read_text(encoding="utf-8"))["checks"][2]
        reference_starts = np.asarray(reference["starts"])
        shifted_starts = np.asarray(transformed["prediction"].get("starts", []))
        ref_report = reference["prediction"]["start_reports"]
        shift_report = transformed["prediction"]["start_reports"]
        for j, (a, b) in enumerate(zip(ref_report, shift_report)):
            field, va, vb = first_difference(a, b)
            rows.append(dict(frame_index=i, start_index=j,
                template_id=reference["selection"]["template_ids"][j],
                input_max_px=transformed["input_max_px"],
                templates_equal=transformed["template_ids_equal"],
                first_trace_difference=field, reference_value=va, transformed_value=vb,
                reference_score=a.get("score"), transformed_score=b.get("score")))
        assert len(reference_starts) == 16
        assert len(ref_report) == len(shift_report) == 16
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "coordinate_trace.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {}
    for i in (180, 403):
        frame = [r for r in rows if r["frame_index"] == i]
        summary[i] = dict(first_diverging_start=next((r["start_index"] for r in frame if r["first_trace_difference"] != "same"), None),
            first_diverging_field=next((r["first_trace_difference"] for r in frame if r["first_trace_difference"] != "same"), None),
            changed_start_reports=sum(r["first_trace_difference"] != "same" for r in frame))
    (OUT / "coordinate_trace_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
