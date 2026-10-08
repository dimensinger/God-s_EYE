"""GT-side diagnostic: refine a clean correct D4 pose against noisy observations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .d4_adapter import _modules
from .error_bank import build_error_bank
from .inject_errors import inject
from .robust_d4_matching import match_anonymous
from .robust_d4_refine import project_state, refine_state
from .scene_generator import generate_scene
from .statistics import write_json
from .white_top5 import prepare_gt, score_pose


ROOT = Path(__file__).resolve().parents[2]


def _q(output):
    return np.concatenate((np.asarray(output["rvec"]).reshape(3),
                           np.asarray(output["tvec"]).reshape(3),
                           np.radians([output["theta1_deg"], output["theta2_deg"]])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--failures", type=Path, required=True)
    parser.add_argument("--clean-d4", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadzone-z", type=float, default=0.0)
    parser.add_argument("--saturation-radius-px", type=float, default=0.0)
    parser.add_argument("--correct-radius-px", type=float, default=5.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    failed = [(row["scene_id"], row["condition"]) for row in
              (json.loads(line) for line in
               (args.failures/"rows.jsonl").read_text(encoding="utf-8").splitlines())
              if not row["top5_pass"]]
    clean_rows = {row["scene_id"]: row for row in
                  (json.loads(line) for line in
                   (args.clean_d4/"rows.jsonl").read_text(encoding="utf-8").splitlines())}
    records = {row["scene_id"]: row for row in
        (json.loads(line) for line in
         (args.failures/"scenes.jsonl").read_text(encoding="utf-8").splitlines())}
    cache = ROOT/"artifacts/a192_gated_fallback_v1/cache/full412_a192_run001/rows.jsonl"
    manifest = ROOT/"external/evaluation_dev_full412/evaluation_manifest.jsonl"
    donors = build_error_bank(cache, manifest)
    geometry = _modules()[2]
    rows = []
    with (args.output/"rows.jsonl").open("x", encoding="utf-8") as stream:
        for scene_id, condition in failed:
            record = records[scene_id]
            scene = generate_scene(scene_id, record["seed"],
                                   width=record["width"], height=record["height"])
            observation = inject(scene, condition, donors, seed=scene.seed*1009+4)
            vertices = np.asarray([point.xy for point in observation.vertices])
            centers = np.asarray([point.xy for point in observation.centers])
            source = next(candidate for candidate in clean_rows[scene_id]["candidates"]
                          if candidate["white_score"]["conservative_pass"])
            q0 = _q(source["output"])
            pv, pc = project_state(q0, scene.K, geometry)
            before_match = match_anonymous(
                vertices, centers, pv, pc, 3.0, 3.0,
                deadzone_z=args.deadzone_z,
                saturation_radius_px=args.saturation_radius_px,
                correct_radius_px=args.correct_radius_px)
            refined = refine_state(q0, vertices, centers, scene.K, geometry,
                                   vertex_sigma=3.0, center_sigma=3.0,
                                   deadzone_z=args.deadzone_z,
                                   saturation_radius_px=args.saturation_radius_px,
                                   correct_radius_px=args.correct_radius_px)
            output = {"rvec": refined.q[:3].reshape(3, 1).tolist(),
                      "tvec": refined.q[3:6].reshape(3, 1).tolist(), "axis": "z",
                      "theta1_deg": float(np.degrees(refined.q[6])),
                      "theta2_deg": float(np.degrees(refined.q[7]))}
            before_score = score_pose(scene, source["output"], prepare_gt(scene))
            after_score = score_pose(scene, output, prepare_gt(scene))
            row = {"scene_id": scene_id, "condition": condition,
                "diagnostic": "ORACLE_DIAGNOSTIC_CLEAN_D4_INITIALIZATION",
                "before_observation_cost": before_match.cost_per_observation,
                "after_observation_cost": refined.match.cost_per_observation,
                "before_pass": before_score["conservative_pass"],
                "after_pass": after_score["conservative_pass"],
                "after_min_iou": after_score.get("native", {}).get("min_iou"),
                "refine_success": refined.success, "jacobian_rank": refined.jacobian_rank,
                "vertex_count": len(vertices), "center_count": len(centers),
                "output": output}
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False)+"\n")
            stream.flush()
            print(json.dumps({"scene": scene_id, "condition": condition,
                "before_cost": row["before_observation_cost"],
                "after_cost": row["after_observation_cost"],
                "after_pass": row["after_pass"], "rank": row["jacobian_rank"]}), flush=True)
    summary = {"n": len(rows), "oracle_refine_pass": sum(row["after_pass"] for row in rows),
               "oracle_refine_failed": [[row["scene_id"], row["condition"]]
                                        for row in rows if not row["after_pass"]]}
    write_json(args.output/"summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
