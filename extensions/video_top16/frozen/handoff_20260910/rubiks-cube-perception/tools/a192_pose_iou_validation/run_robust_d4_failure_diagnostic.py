"""Re-run only failed reference rows with a wider post-refinement pool."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .error_bank import build_error_bank
from .inject_errors import inject
from .robust_d4_adapter import solve_robust_d4
from .scene_generator import generate_scene
from .statistics import write_json
from .white_top5 import prepare_gt, score_pose


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path,
        default=ROOT/"configs/pose/robust_d4_wide_diagnostic.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    write_json(args.output/"config.json", config)
    source_rows = [json.loads(line) for line in
                   (args.source/"rows.jsonl").read_text(encoding="utf-8").splitlines()]
    failures = {(row["scene_id"], row["condition"]) for row in source_rows
                if not row["top5_pass"]}
    records = {row["scene_id"]: row for row in
        (json.loads(line) for line in
         (args.source/"scenes.jsonl").read_text(encoding="utf-8").splitlines())}
    cache = ROOT/"artifacts/a192_gated_fallback_v1/cache/full412_a192_run001/rows.jsonl"
    manifest = ROOT/"external/evaluation_dev_full412/evaluation_manifest.jsonl"
    donors = build_error_bank(cache, manifest)
    rows = []
    with (args.output/"rows.jsonl").open("x", encoding="utf-8") as stream:
        for scene_id, condition in sorted(failures):
            record = records[scene_id]
            scene = generate_scene(scene_id, record["seed"],
                                   width=record["width"], height=record["height"])
            observation = inject(scene, condition, donors, seed=scene.seed*1009+4)
            candidates, diagnostics = solve_robust_d4(
                [point.xy for point in observation.vertices],
                [point.xy for point in observation.centers], scene.K,
                image_size=(scene.width, scene.height), config=config)
            gt = prepare_gt(scene)
            first_pass = None
            scores = []
            for candidate in candidates:
                score = score_pose(scene, candidate["output"], gt)
                scores.append({"rank": candidate["rank"], "score": score})
                if score["conservative_pass"]:
                    first_pass = candidate["rank"]
                    break
            row = {"scene_id": scene_id, "condition": condition,
                   "first_passing_rank": first_pass,
                   "top5_pass": first_pass is not None and first_pass <= 5,
                   "wide_pool_pass": first_pass is not None,
                   "scores": scores, "candidates": candidates,
                   "solver": diagnostics,
                   "vertex_count": len(observation.vertices),
                   "center_count": len(observation.centers),
                   "vertex_fn": observation.vertex_false_negative_count,
                   "vertex_fp": observation.vertex_false_positive_count,
                   "center_fn": observation.center_false_negative_count,
                   "center_fp": observation.center_false_positive_count}
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
            print(json.dumps({"scene": scene_id, "condition": condition,
                "n": len(candidates), "first_pass": first_pass,
                "ms": diagnostics.get("elapsed_ms")}), flush=True)
    summary = {"n": len(rows), "top5_recovered": sum(row["top5_pass"] for row in rows),
               "wide_pool_recovered": sum(row["wide_pool_pass"] for row in rows),
               "still_failed": [[row["scene_id"], row["condition"]] for row in rows
                                if not row["wide_pool_pass"]],
               "first_passing_ranks": [row["first_passing_rank"] for row in rows]}
    write_json(args.output/"summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
