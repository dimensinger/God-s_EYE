"""Independent structural and distribution checks for the realistic 500 set."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def matched_count(gt: np.ndarray, pred: np.ndarray, radius: float = 5.0) -> int:
    if not len(gt) or not len(pred):
        return 0
    distances = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(distances)
    return sum(float(distances[i, j]) <= radius for i, j in zip(rows, cols))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    obs = read_jsonl(args.root / "observations.jsonl")
    gt = read_jsonl(args.root / "hidden_gt.jsonl")
    lineage = read_jsonl(args.root / "error_lineage.jsonl")
    comparison = json.loads((args.root / "comparison.json").read_text(encoding="utf-8"))

    hist = {
        kind: {"missing_5px": Counter(), "extra_5px": Counter()}
        for kind in ("center", "vertex")
    }
    combined_frame_counts: list[tuple[int, int]] = []
    finite = True
    for g, o in zip(gt, obs):
        scene = g["scene"]
        frame_missing = 0
        frame_extra = 0
        for kind, coordinates, visibility, observed in (
            ("center", "centers_xy", "visible_centers", "centers_xy"),
            ("vertex", "corners_xy", "visible_corners", "vertices_xy"),
        ):
            truth = np.asarray(scene[coordinates], float)[np.asarray(scene[visibility], bool)].reshape(-1, 2)
            prediction = np.asarray(o[observed], float).reshape(-1, 2)
            finite &= bool(np.all(np.isfinite(truth)) and np.all(np.isfinite(prediction)))
            matched = matched_count(truth, prediction)
            missing = len(truth) - matched
            extra = len(prediction) - matched
            hist[kind]["missing_5px"][missing] += 1
            hist[kind]["extra_5px"][extra] += 1
            frame_missing += missing
            frame_extra += extra
        combined_frame_counts.append((frame_missing, frame_extra))

    rate_checks = {}
    for kind in ("center", "vertex"):
        real = comparison["full_real_reference_5px"][kind]
        made = comparison["generated_5px"][kind]
        rate_checks[kind] = {
            "missing_rate_absolute_difference": abs(real["missing_per_gt"] - made["missing_per_gt"]),
            "extra_rate_absolute_difference": abs(real["extra_per_gt"] - made["extra_per_gt"]),
            "within_0.6_percentage_point": (
                abs(real["missing_per_gt"] - made["missing_per_gt"]) <= 0.006
                and abs(real["extra_per_gt"] - made["extra_per_gt"]) <= 0.006
            ),
        }
    spatial_checks = {
        kind: {
            key: value
            for key, value in comparison["spatial_comparison"][kind].items()
            if "coarse_4x4" in key
        }
        for kind in ("center", "vertex")
    }
    made_frame = {
        "no_missing_or_extra": sum(a == 0 and b == 0 for a, b in combined_frame_counts) / len(combined_frame_counts),
        "at_least_one_missing": sum(a > 0 for a, _ in combined_frame_counts) / len(combined_frame_counts),
        "at_least_two_missing": sum(a >= 2 for a, _ in combined_frame_counts) / len(combined_frame_counts),
        "at_least_one_extra": sum(b > 0 for _, b in combined_frame_counts) / len(combined_frame_counts),
    }
    real_frame = {
        "no_missing_or_extra": 2395 / 3180,
        "at_least_one_missing": 401 / 3180,
        "at_least_two_missing": 95 / 3180,
        "at_least_one_extra": 642 / 3180,
    }
    keys_obs = [r["frame_key"] for r in obs]
    keys_gt = [r["frame_key"] for r in gt]
    keys_lineage = [r["frame_key"] for r in lineage]
    forbidden = ("rvec_gt", "tvec_gt", "physical_to_slot", "source_frame_id")
    observation_text = "\n".join(json.dumps(r) for r in obs)
    checks = {
        "exactly_500_rows_in_all_three_files": len(obs) == len(gt) == len(lineage) == 500,
        "frame_keys_align": keys_obs == keys_gt == keys_lineage,
        "frame_keys_unique": len(set(keys_obs)) == len(keys_obs),
        "all_coordinates_finite": finite,
        "solver_observations_contain_no_hidden_truth": all(k not in observation_text for k in forbidden),
        "real_rate_difference_within_0.6_percentage_point": all(
            v["within_0.6_percentage_point"] for v in rate_checks.values()
        ),
        "coarse_spatial_shape_is_similar": all(
            metric["total_variation"] < 0.45 and metric["correlation"] > 0.35
            for values in spatial_checks.values() for metric in values.values()
        ),
        "per_frame_error_fractions_within_3_percentage_points": all(
            abs(made_frame[key] - real_frame[key]) <= 0.03 for key in real_frame
        ),
    }
    result = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "rate_checks": rate_checks,
        "generated_per_frame_5px_error_histograms": {
            kind: {name: dict(sorted(counts.items())) for name, counts in values.items()}
            for kind, values in hist.items()
        },
        "spatial_checks": spatial_checks,
        "real_per_frame_5px_fractions": real_frame,
        "generated_per_frame_5px_fractions": made_frame,
    }
    (args.root / "validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
