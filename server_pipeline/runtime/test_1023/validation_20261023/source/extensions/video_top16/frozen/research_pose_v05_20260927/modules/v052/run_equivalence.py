"""Compare v0.5.2 starts with frozen R0; never use GT to select starts."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("D:/Projects/other/GodsEye")
for path in (
    ROOT / "handoff_20260910/rubiks-cube-perception",
    ROOT / "research_pose_v041_20260927",
    ROOT / "research_pose_v042_20260927",
    ROOT / "research_pose_v0421_20260927",
    ROOT / "research_pose_v05_20260927",
):
    sys.path.insert(0, str(path))

from tools.pose_speedup_v05.baseline import BASE, DATA, LIBRARY, fixed_100, prepare_legacy_config

prepare_legacy_config()
from tools.pose_speedup_v041.refine import assign as reference_assign, input_points
from geometry_cache import select_B_cached


HERE = Path(__file__).resolve().parent
REVISION = "near_pi_exact_fallback"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=("fixed100", "full500"), required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    observations = [json.loads(line) for line in (DATA / "observations.jsonl").read_text(encoding="utf-8").splitlines()]
    indices = list(fixed_100()) if args.subset == "fixed100" else list(range(500))
    if args.limit is not None:
        indices = indices[:args.limit]
    outdir = HERE / "artifacts" / args.subset
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for serial, index in enumerate(indices):
        rowfile = outdir / f"{index:04d}.json"
        if rowfile.exists():
            prior = json.loads(rowfile.read_text(encoding="utf-8"))
            if prior.get("implementation_revision") == REVISION:
                rows.append(prior)
                continue
        previous = HERE / "artifacts" / "fixed100" / f"{index:04d}.json"
        if args.subset == "full500" and previous.exists():
            row = json.loads(previous.read_text(encoding="utf-8"))
            if row["frame_index"] != index:
                raise ValueError(f"Previous frame index mismatch at {index}")
            if row.get("implementation_revision") == REVISION:
                rowfile.write_text(json.dumps(row, indent=2), encoding="utf-8")
                rows.append(row)
                continue
        obs = observations[index]
        frozen = json.loads((BASE / "pose/B" / f"{index:04d}.json").read_text(encoding="utf-8"))
        if obs["frame_key"] != frozen["frame_key"]:
            raise ValueError(f"frame_key mismatch at {index}")
        start = time.perf_counter()
        stats = {}
        details = {}
        starts, meta = select_B_cached(obs, LIBRARY, statistics=stats, audit_details=details)
        elapsed_ms = (time.perf_counter() - start) * 1000
        old_ids = frozen["selection"].get("template_ids", [])
        new_ids = meta.get("template_ids", [])
        old_starts = np.asarray(frozen["starts"], dtype=float).reshape(-1, 8)
        new_starts = np.asarray(starts, dtype=float).reshape(-1, 8)
        max_state_error = float(np.max(np.abs(old_starts - new_starts))) if old_starts.shape == new_starts.shape and len(starts) else (0.0 if old_starts.shape == new_starts.shape else float("inf"))
        data, state = input_points(obs)
        selected_score_error = 0.0
        selected_support_mismatch = 0
        if state not in ("NO_ROI", "UNSUPPORTED_ROI_COUNT", "INVALID_ROI", "NO_OBSERVATIONS"):
            id_to_row = {int(value): row for row, value in enumerate(details["pool_ids"])}
            for template_id, q in zip(new_ids, starts):
                row_index = id_to_row[template_id]
                old_score, _, old_support = reference_assign(q, data)
                selected_score_error = max(selected_score_error, abs(old_score - float(details["scores"][row_index])))
                selected_support_mismatch += old_support != int(details["supports"][row_index])
        row = {
            "implementation_revision": REVISION,
            "frame_index": index,
            "frame_key": obs["frame_key"],
            "same_ids": old_ids == new_ids,
            "same_pool_count": frozen["selection"].get("pool") == meta.get("pool"),
            "same_valid_scored": frozen["selection"].get("valid_scored") == meta.get("valid_scored"),
            "max_state_error": max_state_error,
            "max_selected_score_error": selected_score_error,
            "selected_support_mismatch": selected_support_mismatch,
            "elapsed_ms_diagnostic": elapsed_ms,
            **stats,
        }
        rows.append(row)
        rowfile.write_text(json.dumps(row, indent=2), encoding="utf-8")
        with (outdir / "progress.json").open("w", encoding="utf-8") as stream:
            json.dump({"completed": serial + 1, "total": len(indices), "last_index": index}, stream)
        if (serial + 1) % 5 == 0 or serial + 1 == len(indices):
            print(f"{args.subset}: {serial + 1}/{len(indices)}", flush=True)
    with (outdir / "equivalence.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "subset": args.subset,
        "frames": len(rows),
        "same_ids": sum(row["same_ids"] for row in rows),
        "same_pool_count": sum(row["same_pool_count"] for row in rows),
        "same_valid_scored": sum(row["same_valid_scored"] for row in rows),
        "max_state_error": max(row["max_state_error"] for row in rows),
        "max_selected_score_error": max(row["max_selected_score_error"] for row in rows),
        "selected_support_mismatch": sum(row["selected_support_mismatch"] for row in rows),
        "max_visibility_fallback": max(row.get("visibility_fallback", 0) for row in rows),
        "max_guard_fallback": max(row.get("guard_fallback", 0) for row in rows),
        "frame_index_mismatch": [row["frame_index"] for row in rows if not row["same_ids"] or row["max_state_error"] > 1e-6],
        "diagnostic_latency_p50_ms": float(np.percentile([row["elapsed_ms_diagnostic"] for row in rows], 50)),
        "diagnostic_latency_p95_ms": float(np.percentile([row["elapsed_ms_diagnostic"] for row in rows], 95)),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
