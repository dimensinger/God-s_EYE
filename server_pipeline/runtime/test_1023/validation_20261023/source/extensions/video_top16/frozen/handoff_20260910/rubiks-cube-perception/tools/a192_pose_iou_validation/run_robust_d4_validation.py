"""Checkpointed robust-D4 validation on the frozen 40-scene set."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import sys
import time
import hashlib
import shutil

import cv2
import numpy as np
import scipy

from .error_bank import audit_error_bank_replay, build_error_bank
from .inject_errors import inject
from .robust_d4_adapter import solve_robust_d4
from .scene_generator import generate_scene
from .statistics import write_json
from .white_top5 import prepare_gt, score_pose
from .pool_evaluation import evaluate_frozen_pool


ROOT = Path(__file__).resolve().parents[2]
ALL_CONDITIONS = ("C0_clean", "C1_localization", "C2_count", "C3_joint")


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _summarize(rows, top_k=5):
    summary = {}
    for condition in ALL_CONDITIONS:
        group = [row for row in rows if row["condition"] == condition]
        if not group:
            continue
        elapsed = [row["solver"]["elapsed_ms"] for row in group]
        summary[condition] = {
            "n": len(group), "top1_pass": sum(row["top1_pass"] for row in group),
            "top5_pass": sum(row["top5_pass"] for row in group),
            f"top{top_k}_pass": sum(row.get("top_k_pass", row["top5_pass"])
                                      for row in group),
            "no_candidates": sum(not row["candidates"] for row in group),
            "input_insufficient": sum(row["solver"]["status"] == "INSUFFICIENT_POINTS"
                                      for row in group),
            "algebraic_failures": sum(row["solver"].get("algebraic_failures", 0)
                                      for row in group),
            "solve_ms_p50_p95": np.quantile(elapsed, [.5, .95]).tolist(),
            "vertex_fn": sum(row["vertex_fn"] for row in group),
            "vertex_fp": sum(row["vertex_fp"] for row in group),
            "center_fn": sum(row["center_fn"] for row in group),
            "center_fp": sum(row["center_fp"] for row in group),
            "conservative_top_k_pass": sum(any(rank <= top_k for rank in
                row.get('conservative_passing_ranks',[])) for row in group),
            "comparison_native_pass": {name:sum(row.get('selection_comparison',{}).get(
                name,{}).get('native_top_k_pass',False) for row in group)
                for name in ('legacy_point_sort','cover')},
            "preselection_pool_pass": sum(row.get('preselection_pool_pass') is True for row in group),
            "preselection_pool_unknown": sum(row.get('preselection_pool_pass') is None for row in group),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        default=ROOT/"configs/pose/robust_d4_reference.json")
    parser.add_argument("--conditions", nargs="+", choices=ALL_CONDITIONS,
                        default=list(ALL_CONDITIONS))
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--scene-ids", nargs="+", type=int)
    parser.add_argument("--top-k", type=int, default=5,
                        help="evaluate whether one of the first K candidates passes")
    args = parser.parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be positive")
    config = _load_json(args.config)
    source = ROOT/"artifacts/a192_pose_iou_validation_v1/fast_cold_gate/run001"
    frozen = [json.loads(line) for line in
              (source/"scenes.jsonl").read_text(encoding="utf-8").splitlines()][:args.limit]
    if args.scene_ids is not None:
        frozen = [r for r in frozen if r['scene_id'] in args.scene_ids]
        if len(frozen) != len(set(args.scene_ids)):
            raise ValueError('requested scene IDs missing')
    sources = sorted((ROOT/'tools/a192_pose_iou_validation').glob('*.py'))
    sources += sorted((ROOT/'core/metrics').glob('*.py'))
    sources += [ROOT/'core/utils/cube_model.py']
    contract = {'config':config, 'top_k':args.top_k, 'conditions':args.conditions,
                'scenes':frozen, 'source_versions':{
                    str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    rows_path = args.output/"rows.jsonl"
    if args.resume:
        if not args.output.is_dir():
            raise FileNotFoundError(args.output)
        saved_config = _load_json(args.output/"config.json")
        if saved_config != config:
            raise ValueError("resume config differs from frozen config")
        if _load_json(args.output/'run_contract.json') != contract:
            raise ValueError('resume sources, scenes or options differ')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output/"config.json", config)
        write_json(args.output/'run_contract.json', contract)
        for source_path in sources:
            destination = args.output/'source_snapshot'/source_path.relative_to(ROOT)
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source_path,destination)
        (args.output/"scenes.jsonl").write_bytes((source/"scenes.jsonl").read_bytes())
    cache = ROOT/"artifacts/a192_gated_fallback_v1/cache/full412_a192_run001/rows.jsonl"
    manifest = ROOT/"external/evaluation_dev_full412/evaluation_manifest.jsonl"
    donors = build_error_bank(cache, manifest)
    if not args.resume:
        write_json(args.output/"preflight.json", {
            "platform": platform.platform(), "python": sys.version,
            "numpy": np.__version__, "scipy": scipy.__version__, "cv2": cv2.__version__,
            "conditions": args.conditions, "scene_count": len(frozen),
            "error_bank_replay": audit_error_bank_replay(donors, cache),
            "identities_available_to_solver": False,
            "gt_use": "only score frozen ranked candidates",
            "white_acceptance": "one complete ranked pose; one-to-one facelet IoU>.75; GT angle>=80 exempt",
            "top_k": args.top_k,
        })
    rows = ([json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
            if rows_path.is_file() else [])
    completed = {(row["scene_id"], row["condition"]) for row in rows}
    mode = "a" if rows_path.is_file() else "x"
    with rows_path.open(mode, encoding="utf-8") as stream:
        for record in frozen:
            scene = generate_scene(record["scene_id"], record["seed"],
                                   width=record["width"], height=record["height"])
            for actual, expected in ((scene.K, record["K"]),
                                     (scene.rvec_gt, record["rvec_gt"]),
                                     (scene.tvec_gt, record["tvec_gt"]),
                                     (scene.centers_xy, record["centers"]),
                                     (scene.corners_xy, record["corners"])):
                np.testing.assert_array_equal(actual, expected)
            gt = prepare_gt(scene)
            for condition in args.conditions:
                if (scene.scene_id, condition) in completed:
                    continue
                observation = inject(scene, condition, donors,
                                     seed=scene.seed*1009+4)
                candidates, diagnostics = solve_robust_d4(
                    [point.xy for point in observation.vertices],
                    [point.xy for point in observation.centers], scene.K,
                    image_size=(scene.width, scene.height), config=config)
                # Freeze unscored outputs and the preselection pool before any GT
                # comparison; an interrupted evaluator can replay this artifact.
                write_json(args.output/"pools"/f"{scene.scene_id}_{condition}.json",
                           {"candidates": candidates, "solver": diagnostics})
                evaluation_start = time.perf_counter()
                evaluation = evaluate_frozen_pool(candidates, diagnostics,
                    lambda output: score_pose(scene, output, gt), args.top_k)
                first = evaluation["firsts"]
                passing = ([] if first["native_first_rank"] is None else [first["native_first_rank"]])
                conservative_passing = ([] if first["conservative_first_rank"] is None
                                        else [first["conservative_first_rank"]])
                preselection_pass = evaluation["preselection_pool_pass"]
                preselection_first = evaluation["preselection_first_pass_index"]
                selection_comparison = evaluation["selection_comparison"]
                scores_evaluated = evaluation["white_scores_evaluated"]
                evaluation_ms = 1000*(time.perf_counter()-evaluation_start)
                row = {"scene_id": scene.scene_id, "condition": condition,
                    "top1_pass": bool(passing and passing[0] == 1),
                    "top5_pass": any(rank <= 5 for rank in passing),
                    "top_k": args.top_k,
                    "top_k_pass": any(rank <= args.top_k for rank in passing),
                    "output_pool_pass": bool(passing), "passing_ranks": passing,
                    "conservative_passing_ranks": conservative_passing,
                    "preselection_pool_pass": preselection_pass,
                    "preselection_first_pass_index": preselection_first,
                    "selection_comparison": selection_comparison,
                    "white_scores_evaluated": scores_evaluated,
                    "evaluation_ms": evaluation_ms,
                    "evaluation_scope": first['evaluation_scope'],
                    "candidates": candidates, "solver": diagnostics,
                    "donor_ids": observation.donor_ids,
                    "vertex_fn": observation.vertex_false_negative_count,
                    "vertex_fp": observation.vertex_false_positive_count,
                    "center_fn": observation.center_false_negative_count,
                    "center_fp": observation.center_false_positive_count}
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False)+"\n")
                stream.flush()
                write_json(args.output/"status.json", {
                    "state": "RUNNING", "completed_rows": len(rows),
                    "last_scene": scene.scene_id, "last_condition": condition,
                    "updated_unix": time.time(), "summary": _summarize(rows, args.top_k)})
                print(json.dumps({"scene": scene.scene_id, "condition": condition,
                    "n": len(candidates), "top1": row["top1_pass"],
                    "top5": row["top5_pass"], "status": diagnostics["status"],
                    "ms": diagnostics.get("elapsed_ms", 0.0)}), flush=True)
    summary = _summarize(rows, args.top_k)
    write_json(args.output/"summary.json", summary)
    failures = [row for row in rows if not row["top_k_pass"]]
    with (args.output/"failures.jsonl").open("w", encoding="utf-8") as stream:
        for row in failures:
            stream.write(json.dumps(row, allow_nan=False)+"\n")
    write_json(args.output/"status.json", {"state": "COMPLETE",
        "completed_rows": len(rows), "updated_unix": time.time(), "summary": summary})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
