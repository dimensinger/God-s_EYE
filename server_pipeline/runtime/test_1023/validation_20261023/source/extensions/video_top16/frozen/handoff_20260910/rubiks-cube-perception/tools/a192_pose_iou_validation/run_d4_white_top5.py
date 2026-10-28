"""Evaluate supplied D4 anonymous-correspondence solver on frozen clean scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .d4_adapter import solve_d4_top5
from .inject_errors import inject
from .scene_generator import generate_scene
from .statistics import write_json
from .white_top5 import prepare_gt, score_pose


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = ROOT / "artifacts/a192_pose_iou_validation_v1/fast_cold_gate/run001"
    frozen = [json.loads(line) for line in
              (source / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
    (args.output / "scenes.jsonl").write_bytes((source / "scenes.jsonl").read_bytes())
    write_json(args.output / "preflight.json", {
        "method": "supplied complete D4 anonymous-correspondence enumeration",
        "conditions": ["C0_clean"], "scene_count": len(frozen),
        "identities_available_to_solver": False,
        "selection": "four-corner subsets and one anonymous center; stop on full-observation exact fit",
        "ranking": "all observed anonymous corner/center one-to-one reprojection RMS; no GT",
        "acceptance": "white geometry Top-5, one-to-one facelet IoU>.75, GT grazing>=80deg exempt",
        "scope": "noiseless completeness bridge first; A192 noise requires a non-exact D4 extension",
    })
    rows = []
    with (args.output / "rows.jsonl").open("x", encoding="utf-8") as stream:
        for record in frozen:
            scene = generate_scene(record["scene_id"], record["seed"],
                                   width=record["width"], height=record["height"])
            for actual, expected in ((scene.K, record["K"]),
                                     (scene.rvec_gt, record["rvec_gt"]),
                                     (scene.tvec_gt, record["tvec_gt"]),
                                     (scene.centers_xy, record["centers"]),
                                     (scene.corners_xy, record["corners"])):
                np.testing.assert_array_equal(actual, expected)
            observation = inject(scene, "C0_clean", [], seed=scene.seed*1009+4)
            candidates, diagnostics = solve_d4_top5(observation, scene.K)
            gt = prepare_gt(scene)
            for candidate in candidates:
                candidate["white_score"] = score_pose(scene, candidate["output"], gt)
            passing = [item["rank"] for item in candidates
                       if item["white_score"]["conservative_pass"]]
            row = {"scene_id": scene.scene_id, "condition": "C0_clean",
                   "top1_pass": 1 in passing, "top5_pass": bool(passing),
                   "passing_ranks": passing, "candidates": candidates,
                   "solver": diagnostics}
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(json.dumps({"scene": scene.scene_id, "candidates": len(candidates),
                              "top1": row["top1_pass"], "top5": row["top5_pass"],
                              "attempts": diagnostics["subset_attempts"],
                              "ms": diagnostics["elapsed_ms"]}), flush=True)
    times = [row["solver"]["elapsed_ms"] for row in rows]
    summary = {"n": len(rows),
        "top1_pass": sum(row["top1_pass"] for row in rows),
        "top5_pass": sum(row["top5_pass"] for row in rows),
        "no_candidates": sum(not row["candidates"] for row in rows),
        "returned_but_no_pass": sum(bool(row["candidates"]) and not row["top5_pass"]
                                    for row in rows),
        "subset_attempts": sum(row["solver"]["subset_attempts"] for row in rows),
        "algebraic_solves": sum(row["solver"]["algebraic_solves"] for row in rows),
        "caught_failures": sum(row["solver"]["caught_failures"] for row in rows),
        "solve_ms_p50_p95": np.quantile(times, [.5, .95]).tolist(),
        "all_stopped_on_exact_fit": all(row["solver"]["stopped_on_exact_fit"] for row in rows),
    }
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
