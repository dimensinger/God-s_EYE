"""Convert v0.5.1's 60 checked R1 rows into the final audit CSV."""
from __future__ import annotations

import argparse
import csv

from tools.pose_speedup_v05.baseline import COORD_IDS, read_json
from .final_runner import R1_CHECKS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = R1_CHECKS / "r1_coordinate60_summary.json"
    if not source.exists() or read_json(source) != {"n": 60, "passed": 60}:
        raise RuntimeError("The v0.5.1 60/60 coordinate checks are incomplete")
    with (R1_CHECKS / "canonical_input_check.csv").open(encoding="utf-8", newline="") as handle:
        inputs = {(int(row["frame_index"]), row["transform"]): row
                  for row in csv.DictReader(handle) if float(row["quantum_px"]) == 1e-8}
    rows = []
    for frame in COORD_IDS:
        for transform in ("half", "double", "crop_pad"):
            item = read_json(R1_CHECKS / "r1_coordinate60" / f"{frame:04d}_{transform}.json")
            comparison = item["comparison"]
            source_input = inputs[(frame, transform)]
            rows.append(dict(frame_index=frame, transform=transform,
                             input_error_px=source_input["max_after_rounding_px"],
                             template_ids_equal=comparison["template_ids_equal"],
                             max_parameter_difference=comparison["max_parameter_difference"],
                             judgment_equal=comparison["judgment_equal"]))
    from pathlib import Path
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)
    print(f"Exported {len(rows)} strict coordinate checks to {destination}")


if __name__ == "__main__":
    main()
