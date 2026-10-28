"""Check complete v0.5.1 outputs and prepare the final paired audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .baseline import BASE, COORD_IDS, DATA, fixed_100, read_json, read_jsonl

OUT = Path(__file__).resolve().parents[2] / "artifacts/v0.5.1/run001"


def main():
    observations = read_jsonl(DATA / "observations.jsonl")
    truths = read_jsonl(DATA / "hidden_gt.jsonl")
    old = [read_json(BASE / "pose/B" / f"{i:04d}.json") for i in range(500)]
    new = [read_json(OUT / "r1_quality500" / f"{i:04d}.json") for i in range(500)]
    assert len({o["frame_key"] for o in observations}) == 500
    for i, (o, gt, a, b) in enumerate(zip(observations, truths, old, new)):
        assert o["frame_key"] == gt["frame_key"] == a["frame_key"] == b["judgment"]["frame_key"], i
        assert len(b["prediction"]["candidates"]) <= 16
        assert b["selection"]["template_ids"] == a["selection"]["template_ids"], i
    coordinate_rows = [read_json(OUT / "r1_coordinate60" / f"{i:04d}_{name}.json")
        for i in COORD_IDS for name in ("half", "double", "crop_pad")]
    assert len(coordinate_rows) == 60
    assert all(row["comparison"]["output_within_1e_6"] and row["comparison"]["judgment_equal"] for row in coordinate_rows)
    fixed_rows = [read_json(OUT / "r0_fixed100" / f"{i:04d}.json") for i in fixed_100()]
    assert len(fixed_rows) == 100
    assert sum(row["judgment"]["top16"] for row in fixed_rows) == 84
    assert all(row["comparison"]["output_within_1e_6"] and row["comparison"]["judgment_equal"] for row in fixed_rows)
    old_success = [bool(row["judgment"]["top16"]) for row in old]
    new_success = [bool(row["judgment"]["top16"]) for row in new]
    loss = [i for i, (a, b) in enumerate(zip(old_success, new_success)) if a and not b]
    gain = [i for i, (a, b) in enumerate(zip(old_success, new_success)) if b and not a]
    differences = [row["comparison"]["max_parameter_difference"] for row in new]
    parent_differences = []
    same_parent_order = 0
    same_parent_sets = 0
    for a, b in zip(old, new):
        left = a["prediction"]["candidates"]
        right = b["prediction"]["candidates"]
        keys_a = [(c["parent_index"], c["source"]) for c in left]
        keys_b = [(c["parent_index"], c["source"]) for c in right]
        same_parent_order += keys_a == keys_b
        same_parent_sets += set(keys_a) == set(keys_b)
        lookup = {(c["parent_index"], c["source"]):c for c in right}
        matched = []
        for c in left:
            key = (c["parent_index"], c["source"])
            if key not in lookup:
                continue
            other = lookup[key]
            aa = np.asarray(c["rvec"] + c["tvec"] + [c["theta1_deg"], c["theta2_deg"]])
            bb = np.asarray(other["rvec"] + other["tvec"] + [other["theta1_deg"], other["theta2_deg"]])
            matched.append(float(np.max(np.abs(aa-bb))))
        parent_differences.append(max(matched, default=float("nan")))
    summary = dict(n=500, r0_top16=sum(old_success), r1_top16=sum(new_success),
        r0_top1=sum(row["judgment"]["top1"] for row in old),
        r1_top1=sum(row["judgment"]["top1"] for row in new),
        template_ids_equal=sum(row["comparison"]["template_ids_equal"] for row in new),
        candidate_count_equal=sum(row["comparison"]["candidates_count_equal"] for row in new),
        output_within_1e_6=sum(row["comparison"]["output_within_1e_6"] for row in new),
        candidate_parent_order_equal=same_parent_order,
        candidate_parent_set_equal=same_parent_sets,
        judgment_equal=sum(row["comparison"]["judgment_equal"] for row in new),
        lost=loss,gained=gain,
        rankwise_max_parameter_difference_p50=float(np.percentile(differences,50)),
        rankwise_max_parameter_difference_p95=float(np.percentile(differences,95)),
        matched_parent_max_parameter_difference_p50=float(np.nanpercentile(parent_differences,50)),
        matched_parent_max_parameter_difference_p95=float(np.nanpercentile(parent_differences,95)),
        coordinate_checks_passed=60,fixed100_passed=84,
        quality_threshold_passed=sum(new_success)>=376,
        note="R1 is the original R0 solver applied to canonical 1e-8 px inputs; parallel elapsed times are not online latency")
    assert summary["r0_top16"] == 411
    assert summary["r1_top16"] == 410
    assert loss == [249] and gain == []
    (OUT / "R1_quality_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
