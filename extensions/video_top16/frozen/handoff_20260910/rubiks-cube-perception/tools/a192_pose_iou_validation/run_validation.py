"""Run the A192 point-error -> pose -> facelet-IoU propagation study."""
from __future__ import annotations

import argparse
import csv
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.a192_pose_iou_validation.error_bank import (
    audit_error_bank_replay,
    build_error_bank,
    load_error_bank,
    save_error_bank,
)
from tools.a192_pose_iou_validation.facelet_score import evaluate_result
from tools.a192_pose_iou_validation.inject_errors import inject
from tools.a192_pose_iou_validation.scene_generator import generate_scene
from tools.a192_pose_iou_validation.solver_adapter import solve_observation
from tools.a192_pose_iou_validation.statistics import summarize, write_json


CONDITIONS = ("C0_clean", "C1_localization", "C2_count", "C3_joint", "C4_center_only", "C5_vertex_only")
CONDITION_SEEDS = {name: i + 1 for i, name in enumerate(CONDITIONS)}


def _matched_epe(observation) -> float | None:
    values = []
    for item in (*observation.centers, *observation.vertices):
        if not item.is_false_positive and item.source_id is not None:
            # The error is not stored on the observation; this value is filled
            # by the runner from the actual clean/predicted geometry below.
            continue
    return None


def _run_one(scene, condition, observation, repeat, solver, policy, result=None):
    if result is None:
        result = solve_observation(scene, observation, solver=solver, fp_policy=policy)
    score = evaluate_result(scene, result)
    # A descriptive input error statistic, not the acceptance metric.
    errors = []
    for item in observation.centers:
        if not item.is_false_positive and item.source_id is not None:
            errors.append(float(np.linalg.norm(item.xy - scene.centers_xy[item.source_id])))
    for item in observation.vertices:
        if not item.is_false_positive and item.source_id is not None:
            errors.append(float(np.linalg.norm(item.xy - scene.corners_xy[item.source_id])))
    matched_epe = float(np.mean(errors)) if errors else None
    return {
        "scene_id": scene.scene_id,
        "scene_seed": scene.seed,
        "condition": condition,
        "repeat": repeat,
        "solver": solver,
        "fp_policy": policy,
        "solve_success": result.success,
        "system_pass": bool(score.get("system_pass", False)),
        "pose_pass": bool(score.get("pose_pass", False)),
        "output_pass": bool(score.get("output_pass", False)),
        "clean_solvable": False,
        "threshold_sensitive": bool(score.get("threshold_sensitive", False)),
        "min_output_iou_eval": score.get("min_output_iou_eval"),
        "failed_eval_facelet_ids": score.get("failed_eval_facelet_ids", []),
        "grazing_ids": score.get("grazing_ids", []),
        "eval_ids": score.get("eval_ids", []),
        "facelets": score.get("facelets", {}),
        "donor_ids": list(observation.donor_ids),
        "donor_fallback_count": observation.fallback_count,
        "false_negative_count": observation.false_negative_count,
        "false_positive_count": observation.false_positive_count,
        "center_false_negative_count": observation.center_false_negative_count,
        "vertex_false_negative_count": observation.vertex_false_negative_count,
        "center_false_positive_count": observation.center_false_positive_count,
        "vertex_false_positive_count": observation.vertex_false_positive_count,
        "matched_epe_mean_px": matched_epe,
        "centers_used": result.centers_used,
        "vertices_used": result.vertices_used,
        "out_of_frame_rejected": result.out_of_frame_rejected,
        "output_axis": result.output.get("axis") if isinstance(result.output, dict) else None,
        "output_theta1_deg": result.output.get("theta1_deg") if isinstance(result.output, dict) else None,
        "output_theta2_deg": result.output.get("theta2_deg") if isinstance(result.output, dict) else None,
        "solver_error": result.output.get("error") if isinstance(result.output, dict) else None,
        "status": score.get("status"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("smoke", "pilot", "formal"), default="smoke")
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--scenes", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "external/evaluation_dev_full412/evaluation_manifest.jsonl")
    parser.add_argument("--rows", type=Path, default=ROOT / "artifacts/a192_gated_fallback_v1/cache/full412_a192_run001/rows.jsonl")
    args = parser.parse_args()
    defaults = {"smoke": (40, 2), "pilot": (300, 2), "formal": (5000, 3)}
    scenes_n, repeats = defaults[args.profile]
    scenes_n = int(args.scenes or scenes_n)
    repeats = int(args.repeats or repeats)
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.output}")
    args.output.mkdir(parents=True)
    bank_path = args.output.parent.parent / "error_bank" / "a192_donors.jsonl"
    if bank_path.exists():
        donors = load_error_bank(bank_path)
    else:
        donors = build_error_bank(args.rows, args.manifest)
        save_error_bank(donors, bank_path)
    replay_audit = audit_error_bank_replay(donors, args.rows)
    manifest_records = [
        json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    image_sizes = [
        (int(record["image_width"]), int(record["image_height"]))
        for record in manifest_records
        if int(record.get("image_width", 0)) > 0 and int(record.get("image_height", 0)) > 0
    ]
    if not image_sizes:
        raise RuntimeError("manifest contains no valid image sizes")
    write_json(args.output / "error_bank_replay.json", replay_audit)
    write_json(args.output / "preflight.json", {
        "profile": args.profile, "seed": args.seed, "scenes": scenes_n,
        "repeats": repeats, "conditions": list(CONDITIONS),
        "donors": len(donors), "rows": str(args.rows.resolve()),
        "manifest": str(args.manifest.resolve()),
        "manifest_image_sizes": {
            f"{width}x{height}": image_sizes.count((width, height))
            for width, height in sorted(set(image_sizes))
        }, "solver_settings": {
            "color_oracle_id": "production solve_pose_color_aware, max_nfev=50, serial axes",
            "anonymous_v1": "production solve_pose_v1, n_candidates=40, top_k=4, max_nfev=50",
        }, "error_bank_replay": replay_audit,
    })
    scene_rows = []
    rows: list[dict] = []
    # Keep one process-local scene object and rerun all paired conditions.
    for scene_id in range(scenes_n):
        scene_seed = args.seed + scene_id * 100003
        size_rng = np.random.default_rng(scene_seed ^ 0x51A7E)
        width, height = image_sizes[int(size_rng.integers(0, len(image_sizes)))]
        scene = generate_scene(scene_id, scene_seed, width=width, height=height)
        scene_rows.append({
            "scene_id": scene.scene_id, "seed": scene.seed,
            "width": scene.width, "height": scene.height,
            "cube_bbox": list(scene.cube_bbox), "axis": scene.axis,
            "theta1_deg": scene.theta1_deg, "theta2_deg": scene.theta2_deg,
            "moves": list(scene.moves), "physical_to_slot": list(scene.physical_to_slot),
            "visible_centers": np.flatnonzero(scene.gt_visible_center_mask).tolist(),
            "visible_corners": np.flatnonzero(scene.gt_visible_corner_mask).tolist(),
            "gt_visible_facelets": list(scene.gt_render.visible_physical_ids),
        })
        for condition in CONDITIONS:
            for repeat in range(1 if condition == "C0_clean" else repeats):
                observation = inject(
                    scene, condition, donors,
                    seed=scene.seed * 1009 + repeat * 17 + CONDITION_SEEDS[condition],
                )
                color_opt = solve_observation(
                    scene, observation, solver="color_oracle_id",
                    fp_policy="center_fp_optimistic",
                )
                rows.append(_run_one(
                    scene, condition, observation, repeat, "color_oracle_id",
                    "center_fp_optimistic", color_opt,
                ))
                if observation.center_false_positive_count == 0:
                    color_stress = replace(
                        color_opt, fp_policy="center_fp_stress", center_fp_used=0)
                else:
                    color_stress = solve_observation(
                        scene, observation, solver="color_oracle_id",
                        fp_policy="center_fp_stress",
                    )
                rows.append(_run_one(
                    scene, condition, observation, repeat, "color_oracle_id",
                    "center_fp_stress", color_stress,
                ))
                rows.append(_run_one(
                    scene, condition, observation, repeat, "anonymous_v1",
                    "anonymous",
                ))
        if (scene_id + 1) % 10 == 0:
            print(json.dumps({"generated": scene_id + 1, "total": scenes_n}), flush=True)
    # clean_solvable is defined within the exact same solver/policy and scene.
    clean_keys = {(r["scene_id"], r["solver"], r["fp_policy"]): bool(r["system_pass"])
                  for r in rows if r["condition"] == "C0_clean"}
    for row in rows:
        row["clean_solvable"] = clean_keys.get((row["scene_id"], row["solver"], row["fp_policy"]), False)
    (args.output / "scenes.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in scene_rows), encoding="utf-8")
    (args.output / "rows.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n" for x in rows), encoding="utf-8")
    summary = summarize(rows, bootstrap=args.bootstrap)
    write_json(args.output / "summary.json", summary)
    with (args.output / "condition_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fieldnames = ["condition", "solver", "fp_policy", "frames", "solver_success_rate",
                      "system_pass_rate", "pass_rate_on_clean_solvable", "threshold_sensitive_rate",
                      "min_iou_p05", "min_iou_p50", "false_negative_mean", "false_positive_mean"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for key, value in summary.items():
            condition, solver, policy = key.split("|", 2)
            writer.writerow({"condition": condition, "solver": solver, "fp_policy": policy, **{
                name: value.get(name) for name in fieldnames[3:]
            }})
    report_lines = [
        f"# A192误差向位姿与逐色块IoU传导验证：{args.profile}", "",
        f"场景数：{scenes_n}；每个非clean条件重复：{repeats}；seed：{args.seed}。", "",
        "本报告使用真实full412缓存建立的联合误差donor，未重新运行图像模型。GT和预测均使用当前生产坐标约定；本轮不评价RGB颜色分类、定位器、分割、手遮挡或离散颜色状态恢复。", "",
        "主门：GT视角<80°的每个物理色块身份正确且IoU严格>0.75；GT视角≥80°豁免。", "",
        "| 条件 | 求解器 | 中心FP策略 | 帧数 | 求解成功率 | IoU通过率 | clean可解分母内通过率 | 最小IoU p05 | 阈值敏感率 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, value in summary.items():
        condition, solver, policy = key.split("|", 2)
        report_lines.append(
            f"| {condition} | {solver} | {policy} | {value['frames']} | "
            f"{value['solver_success_rate']:.3f} | {value['system_pass_rate']:.3f} | "
            f"{value['pass_rate_on_clean_solvable'] if value['pass_rate_on_clean_solvable'] is not None else 'NA'} | "
            f"{value['min_iou_p05'] if value['min_iou_p05'] is not None else 'NA'} | "
            f"{value['threshold_sensitive_rate']:.3f} |"
        )
    report_lines += ["", "## 证据边界", "", "这是A192关键点经验误差模型下的几何传导验证，不是真实RGB图像端到端验收。当前验证共享GT离散physical_to_slot状态，以隔离连续位姿误差；不评价颜色身份和beam-search状态恢复。", ""]
    (args.output / "final_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    (args.output / "limitations.md").write_text(
        "本目录结果仅覆盖冻结的A192误差库、无外部遮挡、当前生产针孔几何和本次scene分布。\n"
        "匿名v1轨是对照，不代表当前color-aware生产路径。中心FP因无RGB以optimistic/stress两条边界报告。\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "COMPLETED", "scenes": scenes_n, "rows": len(rows), "output": str(args.output.resolve())}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
