"""Summarize the exact error content of the final 512-frame pose input."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


KINDS = ("center", "vertex")


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def by_key(items: list[dict]) -> dict[str, dict]:
    return {canonical_key(row["frame_key"]): row for row in items}


def canonical_key(value: str) -> str:
    parts = value.split(":")
    return ":".join(parts[:2])


def points(row: dict, kind: str) -> np.ndarray:
    key = "centers_xy" if kind == "center" else "vertices_xy"
    return np.asarray(row.get(key, []), dtype=float).reshape(-1, 2)


def observations(row: dict, kind: str) -> list[dict]:
    key = "center_observations" if kind == "center" else "vertex_observations"
    return row.get(key, [])


def distribution(values: list[int]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(Counter(values).items())}


def percentiles(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    if not len(array):
        return {"count": 0}
    return {
        "count": int(len(array)),
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "maximum": float(array.max()),
        "within_1px": int(np.sum(array <= 1.0)),
        "within_3px": int(np.sum(array <= 3.0)),
        "within_5px": int(np.sum(array <= 5.0)),
        "over_5px": int(np.sum(array > 5.0)),
        "over_10px": int(np.sum(array > 10.0)),
        "over_20px": int(np.sum(array > 20.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base = args.run / "p2" / "confirmation"
    sources = {
        name: by_key(rows(base / name / "observations.jsonl"))
        for name in ("C0", "L", "LF", "LM")
    }
    final = by_key(rows(base / "J_observed_replacements_v1" / "observations.jsonl"))
    replacement_rows = rows(
        base / "J_observed_replacements_v1" / "replacement_records.jsonl"
    )
    replacements = {canonical_key(row["frame_key"]): row for row in replacement_rows}

    migrations = rows(base / "migration_rows.jsonl")
    migration_by_index = {int(row["scene_index"]): row for row in migrations}
    for key, record in replacements.items():
        migration_by_index[int(key.split(":")[1])] = record["migration"]
        for name in ("C0", "L", "LF", "LM"):
            sources[name][key] = record["variants"][name]

    per_frame = []
    residuals = {kind: [] for kind in KINDS}
    missing_uv = {kind: [] for kind in KINDS}
    totals = {
        kind: {"gt": 0, "matched": 0, "false_negative": 0, "false_positive": 0,
               "primary_extra": 0, "additional_roi_observations": 0}
        for kind in KINDS
    }

    for key in sorted(final):
        frame = {"frame_key": final[key]["frame_key"]}
        for kind in KINDS:
            clean = points(sources["C0"][key], kind)
            located = points(sources["L"][key], kind)
            kept = points(sources["LM"][key], kind)
            observed = points(final[key], kind)
            full = points(sources["LF"][key], kind)
            if len(clean) != len(located):
                raise AssertionError((key, kind, len(clean), len(located)))

            if len(kept):
                cost = np.linalg.norm(located[:, None] - kept[None, :], axis=2)
                li, ki = linear_sum_assignment(cost)
                if float(cost[li, ki].max()) > 1e-7:
                    raise AssertionError((key, kind, float(cost[li, ki].max())))
                kept_indices = sorted(int(i) for i in li)
            else:
                kept_indices = []
            missing_indices = sorted(set(range(len(clean))) - set(kept_indices))
            errors = [float(np.linalg.norm(located[i] - clean[i])) for i in kept_indices]

            obs_meta = observations(sources["C0"][key], kind)
            for index in missing_indices:
                missing_uv[kind].append([float(v) for v in obs_meta[index]["xy_roi_norm"]])

            fn = len(missing_indices)
            fp = len(observed) - len(kept_indices)
            if fp < 0:
                raise AssertionError((key, kind, fp))
            residuals[kind].extend(errors)
            totals[kind]["gt"] += len(clean)
            totals[kind]["matched"] += len(kept_indices)
            totals[kind]["false_negative"] += fn
            totals[kind]["false_positive"] += fp
            primary_extra = len(full) - len(located)
            additional = sum(
                len(box.get("points", {}).get(kind, []))
                for box in final[key].get("observed_rois", [])
                if box.get("role") != "primary"
            )
            totals[kind]["primary_extra"] += primary_extra
            totals[kind]["additional_roi_observations"] += additional
            frame[f"{kind}_gt"] = len(clean)
            frame[f"{kind}_matched"] = len(kept_indices)
            frame[f"{kind}_fn"] = fn
            frame[f"{kind}_fp"] = fp
            frame[f"{kind}_primary_extra"] = primary_extra
            frame[f"{kind}_additional_roi_observations"] = additional
            frame[f"{kind}_error_mean_px"] = float(np.mean(errors)) if errors else None
            frame[f"{kind}_error_max_px"] = float(np.max(errors)) if errors else None
        frame["fn"] = frame["center_fn"] + frame["vertex_fn"]
        frame["fp"] = frame["center_fp"] + frame["vertex_fp"]
        per_frame.append(frame)

    for kind in KINDS:
        totals[kind]["fn_rate"] = totals[kind]["false_negative"] / totals[kind]["gt"]
        denom = totals[kind]["matched"] + totals[kind]["false_positive"]
        totals[kind]["fp_fraction_of_observations"] = totals[kind]["false_positive"] / denom

    all_errors = residuals["center"] + residuals["vertex"]
    all_uv = missing_uv["center"] + missing_uv["vertex"]
    uv_array = np.asarray(all_uv, dtype=float).reshape(-1, 2)
    grid = np.zeros((5, 5), dtype=int)
    for u, v in uv_array:
        x = int(np.clip(np.floor(u * 5), 0, 4))
        y = int(np.clip(np.floor(v * 5), 0, 4))
        grid[y, x] += 1

    supplement_missing = 0
    supplement_total = 0
    for migration in migration_by_index.values():
        for item in migration.get("supplements", []):
            if str(item.get("reason", "")).startswith("position_only_"):
                continue
            supplement_total += 1
            supplement_missing += int(item.get("state") == "missing")

    result = {
        "dataset": "p2/confirmation/J_observed_replacements_v1",
        "frames": len(per_frame),
        "replaced_originally_empty_frames": sorted(replacements),
        "class_swap_events_in_source_bank": 0,
        "totals": totals,
        "combined": {
            "gt": sum(totals[k]["gt"] for k in KINDS),
            "matched": sum(totals[k]["matched"] for k in KINDS),
            "false_negative": sum(totals[k]["false_negative"] for k in KINDS),
            "false_positive": sum(totals[k]["false_positive"] for k in KINDS),
            "primary_extra": sum(totals[k]["primary_extra"] for k in KINDS),
            "additional_roi_observations": sum(
                totals[k]["additional_roi_observations"] for k in KINDS),
            "frames_with_fn": sum(row["fn"] > 0 for row in per_frame),
            "frames_with_fp": sum(row["fp"] > 0 for row in per_frame),
            "frames_with_both": sum(row["fn"] > 0 and row["fp"] > 0 for row in per_frame),
            "fn_per_frame": distribution([row["fn"] for row in per_frame]),
            "fp_per_frame": distribution([row["fp"] for row in per_frame]),
            "largest_fp_frames": [
                {"frame_key": row["frame_key"], "fp": row["fp"]}
                for row in sorted(per_frame, key=lambda row: (-row["fp"], row["frame_key"]))[:15]
                if row["fp"] > 0
            ],
            "frames_with_any_matched_error_over_5px": sum(
                max(row.get("center_error_max_px") or 0.0,
                    row.get("vertex_error_max_px") or 0.0) > 5.0
                for row in per_frame
            ),
        },
        "per_class_per_frame": {
            kind: {
                "fn": distribution([row[f"{kind}_fn"] for row in per_frame]),
                "fp": distribution([row[f"{kind}_fp"] for row in per_frame]),
            }
            for kind in KINDS
        },
        "pixel_error_px": {
            "combined": percentiles(all_errors),
            **{kind: percentiles(residuals[kind]) for kind in KINDS},
        },
        "missing_position_roi_normalized": {
            "count": len(all_uv),
            "mean_uv": uv_array.mean(axis=0).tolist() if len(uv_array) else None,
            "grid_5x5_rows_top_to_bottom": grid.tolist(),
            "center_count": len(missing_uv["center"]),
            "vertex_count": len(missing_uv["vertex"]),
        },
        "mapping": {
            "supplemented_target_records": supplement_total,
            "false_negatives_from_supplemented_missing_records": supplement_missing,
            "rule": "Target GT points are associated to real-frame GT records in normalized ROI coordinates; direct Hungarian assignment is accepted within normalized distance 0.25, otherwise the nearest same-video then same-split record is used.",
            "explicit_hand_occlusion_heatmap_used": False,
        },
        "per_frame": per_frame,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_frame"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
