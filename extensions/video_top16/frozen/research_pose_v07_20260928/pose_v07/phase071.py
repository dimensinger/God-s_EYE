"""v0.7.1 same-start controls and reproducible quality/timing records."""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.metadata
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import (ART, CHECKPOINT, DATA, FINAL, REPO, V5, V6,
                     dataset_rows, infer_from_starts, make_pipeline, read_jsonl,
                     select_starts, val256_indices, val200_indices)
from tools.pose_speedup_v041.full500 import judge_until_hit
from tools.pose_speedup_v05.baseline import COORD_IDS, TIMING_IDS, fixed_100


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def status(state: str, **extra):
    save_json(ART / "STATUS.json", {"phase": "071", "status": state,
              "pid": os.getpid(), "updated_utc": datetime.now(timezone.utc).isoformat(), **extra})


def freeze_val200():
    """Filter completed VAL256 records; never invoke inference or the GT judge."""
    ids = val200_indices()
    observations, _, selected = dataset_rows("val200")
    if ids != selected:
        raise RuntimeError("VAL200 dataset and frozen indices disagree")
    keys = [observations[i]["frame_key"] for i in ids]
    saved = json.loads((ART / "val200_indices.json").read_text(encoding="utf-8"))
    if saved.get("frame_keys") != keys:
        raise RuntimeError("VAL200 stored frame keys disagree with observations")
    timing_ids = ids[:20]
    save_json(ART / "timing20.json", {"source": "val200_indices.json",
               "indices": timing_ids, "frame_keys": keys[:20]})
    start_rows = load_cache("val256")
    if not set(ids) <= set(start_rows):
        raise RuntimeError("VAL200 starts missing from existing VAL256 cache")
    with _cache_path("val200").open("w", encoding="utf-8", newline="\n") as stream:
        for i, key in zip(ids, keys):
            row = dict(start_rows[i], dataset="val200")
            if row["frame_key"] != key:
                raise RuntimeError(f"Wrong cached start frame key at {i}")
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    target = ART / "quality/val200"
    target.mkdir(parents=True, exist_ok=True)
    summary = {}
    per_frame = []
    for variant in ("R_full", "R_short", "M_short"):
        original = read_jsonl(ART / f"quality/val256/{variant}.jsonl")
        if len(original) != 256:
            raise RuntimeError(f"Incomplete historical VAL256 results: {variant}")
        by_index = {int(row["frame_index"]): row for row in original}
        if len(by_index) != 256 or set(by_index) != set(val256_indices()):
            raise RuntimeError(f"Wrong historical VAL256 indices: {variant}")
        chosen = [by_index[i] for i in ids]
        if [r["frame_key"] for r in chosen] != keys:
            raise RuntimeError(f"Wrong historical VAL256 keys: {variant}")
        with (target / f"{variant}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in chosen:
                kept = dict(row, dataset="val200", provenance="filtered_existing_val256")
                stream.write(json.dumps(kept, ensure_ascii=False, allow_nan=False) + "\n")
        summary[variant] = {"n": 200,
                            "top1": sum(bool(row["judgment"]["top1"]) for row in chosen),
                            "top16": sum(bool(row["judgment"]["top16"]) for row in chosen),
                            "empty": sum(not row["prediction"]["candidates"] for row in chosen),
                            "shortfall": sum(len(row["prediction"]["candidates"]) < 16 for row in chosen)}
        for row in chosen:
            prediction = row["prediction"]
            per_frame.append({"dataset": "val200", "frame_index": row["frame_index"],
                              "frame_key": row["frame_key"], "variant": variant,
                              "top1": int(bool(row["judgment"]["top1"])),
                              "top16": int(bool(row["judgment"]["top16"])),
                              "candidate_count": len(prediction["candidates"]),
                              "empty": int(not prediction["candidates"]),
                              "shortfall": int(len(prediction["candidates"]) < 16),
                              "matrix_steps": prediction.get("work_counts", {}).get("matrix_steps"),
                              "accepted_steps": sum(prediction.get("stage_counts", {}).get(k, {}).get("accepted_steps", 0)
                                                    for k in ("coarse", "strict")),
                              "rejected_steps": sum(prediction.get("stage_counts", {}).get(k, {}).get("rejected_steps", 0)
                                                    for k in ("coarse", "strict"))})
    with (ART / "quality_per_frame.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_frame[0]))
        writer.writeheader()
        writer.writerows(per_frame)
    controls_path = ART / "controls.json"
    controls = json.loads(controls_path.read_text(encoding="utf-8")) if controls_path.is_file() else {}
    controls["quality_dataset"] = "val200"
    controls["quality_limit"] = 200
    controls["quality_source"] = "existing_val256_records"
    controls["timing_indices"] = timing_ids
    save_json(controls_path, controls)
    save_json(ART / "quality_val200_summary.json", summary)
    status("running", step="val200_reused", completed_frames=200,
           next_step="formal_timing20")
    return summary


def _cache_path(name: str) -> Path:
    return ART / "starts" / f"{name}.jsonl"


def load_cache(name: str) -> dict[int, dict]:
    return {int(row["frame_index"]): row for row in read_jsonl(_cache_path(name))}


def snapshot():
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "starts").mkdir(exist_ok=True)
    snapshot_dir = ART / "snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    for name, path in {
        "final_066.json": FINAL,
        "model_067.json": V6 / "artifacts/067/model/config.json",
        "reference_r1.json": V5 / "artifacts/v0.5.7/final_r1/final_config.json",
        "composition_066.py": V6 / "pose_v06/composition_066.py",
        "pipeline_067.py": V6 / "pose_v06/pipeline_067.py",
        "batch_pose_066.py": V6 / "pose_v06/batch_pose_066.py",
        "model_067.py": V6 / "pose_v06/model_067.py",
    }.items():
        shutil.copy2(path, snapshot_dir / name)
    versions = {}
    for name in ("numpy", "scipy", "numba", "torch", "opencv-python"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    cfg = {"phase": "071", "final_066": str(FINAL), "checkpoint_067": str(CHECKPOINT),
           "dataset_dev": str(DATA), "dataset_validation": str(V6 / "inputs/067/validation"),
           "camera": {"width": 1280, "height": 720, "fx": 1920, "fy": 1920,
                      "cx": 640, "cy": 360}, "library_templates": 294912,
           "starts": 16, "threads": 1, "python": sys.executable, "versions": versions,
           "fixed100": list(fixed_100()), "timing20": list(TIMING_IDS),
           "coordinate_ids": list(COORD_IDS), "val256": val256_indices(),
           "variants": {
               "R_full": {"model": False, "config": "066 original"},
               "R_short": {"model": False, "coarse": False, "outer": 1, "max_nfev": 2,
                           "ranking": "067 merge"},
               "M_short": {"model": True, "passes": 1, "coarse": False,
                           "outer": 1, "max_nfev": 2, "ranking": "067 merge"}},
           "max_nfev_note": "custom optimizer matrix trial steps per outer pass, not residual calls"}
    save_json(ART / "config.json", cfg)
    save_json(ART / "controls.json", cfg)
    status("prepared", completed_frames=0, next_step="same-start cache and replay")
    return cfg


def cache_dataset(name: str, pipe=None):
    path = _cache_path(name)
    observations, _, ids = dataset_rows(name)
    rows = load_cache(name) if path.is_file() else {}
    if any(i not in ids or row["frame_key"] != observations[i]["frame_key"]
           for i, row in rows.items()):
        raise RuntimeError(f"Stale start cache: {path}")
    if set(rows) == set(ids):
        return rows
    pipe = pipe or make_pipeline("R_full")
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for count, i in enumerate(ids, 1):
            if i in rows:
                continue
            _, starts, selection = select_starts(pipe, observations[i])
            _, check, check_selection = select_starts(pipe, observations[i])
            if (selection.get("template_ids") != check_selection.get("template_ids")
                    or len(starts) != len(check)
                    or any(not np.allclose(a, b, rtol=0, atol=1e-12)
                           for a, b in zip(starts, check))):
                raise RuntimeError(f"Nondeterministic starts at {name}:{i}")
            row = {"dataset": name, "frame_index": i, "frame_key": observations[i]["frame_key"],
                   "starts": [np.asarray(q, float).tolist() for q in starts],
                   "selection": selection}
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            rows[i] = row
            if count % 50 == 0:
                status("running", step=f"cache_{name}", completed_frames=count,
                       total_frames=len(ids), next_step="replay")
    return rows


def cache_all():
    pipe = make_pipeline("R_full")
    dev = cache_dataset("dev100", pipe)
    validation = cache_dataset("validation", pipe)
    ids = val256_indices()
    with _cache_path("val256").open("w", encoding="utf-8", newline="\n") as out:
        for i in ids:
            row = dict(validation[i], dataset="val256")
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return {"dev100": len(dev), "val256": len(ids), "validation": len(validation)}


def _old_row(variant: str, i: int):
    if variant == "M_short":
        path = V6 / f"artifacts/067/eval/dev100_pass1/rows/{i:05d}.json"
    else:
        path = V6 / f"artifacts/066/stages/v065/rows/{i:04d}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _candidate_diff(a: dict, b: dict):
    if len(a["candidates"]) != len(b["candidates"]):
        return "candidate_count"
    for rank, (x, y) in enumerate(zip(a["candidates"], b["candidates"])):
        for key in ("parent_index", "source", "candidate_id"):
            if x.get(key) != y.get(key):
                return f"rank{rank}.{key}"
        for key in ("rvec", "tvec", "theta1_deg", "theta2_deg", "observation_cost"):
            if not np.allclose(x[key], y[key], atol=1e-6, rtol=0):
                return f"rank{rank}.{key}"
    return None


def replay20():
    observations, _, ids = dataset_rows("fixed20")
    pipes = {name: make_pipeline(name) for name in ("R_full", "R_short", "M_short")}
    rows = []
    for i in ids:
        current, starts, selection = select_starts(pipes["R_full"], observations[i])
        for name in ("R_full", "M_short"):
            prediction, real_sel, _ = pipes[name].infer(observations[i])
            old = _old_row(name, i)
            diff = _candidate_diff(prediction, old["prediction"]) if old is not None else None
            replay, _, _ = infer_from_starts(pipes[name], observations[i], starts, selection)
            replay_diff = _candidate_diff(replay, prediction)
            same_sel = real_sel.get("template_ids") == selection.get("template_ids")
            rows.append({"frame_index": i, "variant": name,
                         "historical_candidate_difference": diff,
                         "historical_row_available": old is not None,
                         "cached_replay_difference": replay_diff,
                         "same_selection_ids": same_sel})
            if diff or replay_diff or not same_sel:
                save_json(ART / "replay20.json", rows)
                status("failed", step="replay20", frame_index=i,
                       reason=f"{name}: old={diff}, cache={replay_diff}, same_sel={same_sel}")
                raise RuntimeError(f"Historical replay failed at {name}:{i}")
    # A zero-returning model must leave the same states and therefore the same output.
    import torch
    class Zero(torch.nn.Module):
        def forward(self, *features):
            return torch.zeros((features[0].shape[0], 8), dtype=features[0].dtype)
    model = pipes["M_short"]
    saved = model.model
    model.model = Zero()
    try:
        for i in ids:
            _, starts, selection = select_starts(pipes["R_full"], observations[i])
            zero, _, _ = infer_from_starts(model, observations[i], starts, selection)
            short, _, _ = infer_from_starts(pipes["R_short"], observations[i], starts, selection)
            diff = _candidate_diff(zero, short)
            rows.append({"frame_index": i, "variant": "zero_network_vs_R_short",
                         "difference": diff})
            if diff:
                raise RuntimeError(f"Zero model differs from R_short at {i}: {diff}")
    finally:
        model.model = saved
    save_json(ART / "replay20.json", rows)
    return rows


def quality(name: str, variants=("R_full", "R_short", "M_short")):
    observations, gt, ids = dataset_rows(name)
    cache = load_cache(name)
    folder = ART / "quality" / name
    folder.mkdir(parents=True, exist_ok=True)
    pipes = {variant: make_pipeline(variant) for variant in variants}
    lineage = read_jsonl(DATA / "error_lineage.jsonl") if name.startswith("dev") else None
    for variant, pipe in pipes.items():
        out = folder / f"{variant}.jsonl"
        existing = {int(r["frame_index"]): r for r in read_jsonl(out)} if out.is_file() else {}
        if any(i not in ids or r["frame_key"] != observations[i]["frame_key"] for i, r in existing.items()):
            raise RuntimeError(f"Stale quality file: {out}")
        if set(existing) == set(ids):
            continue
        if name == "validation" and variant == "M_short" and not existing:
            # The frozen v0.6.7 result uses this exact checkpoint, data and
            # 1-pass configuration. Replay20 above verifies the online path.
            historical = V6 / "artifacts/067/eval/validation_pass1/rows"
            old = [json.loads((historical / f"{i:05d}.json").read_text(encoding="utf-8"))
                   for i in ids]
            if len(old) != 1000 or any(row["frame_key"] != observations[i]["frame_key"] or
                                        row["selection"].get("template_ids") != cache[i]["selection"].get("template_ids")
                                        for i, row in enumerate(old)):
                raise RuntimeError("Historical validation M_short input/starts differ")
            with out.open("w", encoding="utf-8", newline="\n") as stream:
                for i, row in enumerate(old):
                    stream.write(json.dumps({"dataset": name, "frame_index": i,
                        "frame_key": row["frame_key"], "variant": variant,
                        "prediction": row["prediction"], "selection": row["selection"],
                        "judgment": row["judgment"],
                        "diagnostic_adjust_only_times": row["times"],
                        "provenance": "frozen_v067_validation_pass1"},
                        ensure_ascii=False, allow_nan=False) + "\n")
            continue
        with out.open("a", encoding="utf-8", newline="\n") as stream:
            for count, i in enumerate(ids, 1):
                if i in existing:
                    continue
                pred, selection, times = infer_from_starts(pipe, observations[i], cache[i]["starts"], cache[i]["selection"])
                judgment = judge_until_hit(pred, gt[i])
                row = {"dataset": name, "frame_index": i, "frame_key": observations[i]["frame_key"],
                       "variant": variant, "prediction": pred, "selection": selection,
                       "judgment": judgment, "diagnostic_adjust_only_times": times}
                if lineage is not None:
                    k = lineage[i]["kinds"]
                    row["error_counts"] = {kind: {"missing": len(k[kind]["missing_indices"]),
                                                  "extra": len(k[kind]["extras"])}
                                           for kind in ("vertex", "center")}
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                if count % 25 == 0:
                    status("running", step=f"quality_{name}_{variant}", completed_frames=count,
                           total_frames=len(ids), next_step="other quality controls")
    summarize_quality()


def summarize_quality():
    rows = []
    for folder in sorted((ART / "quality").glob("*")):
        for file in sorted(folder.glob("*.jsonl")):
            for row in read_jsonl(file):
                pred = row["prediction"]
                obs = row.get("error_counts", {})
                row_out = {"dataset": row["dataset"], "frame_index": row["frame_index"],
                           "frame_key": row["frame_key"], "variant": row["variant"],
                           "top1": int(bool(row["judgment"]["top1"])),
                           "top16": int(bool(row["judgment"]["top16"])),
                           "candidate_count": len(pred["candidates"]),
                           "empty": int(not pred["candidates"]),
                           "shortfall": int(len(pred["candidates"]) < 16),
                           "vertices": None, "centers": None,
                           "missing_vertices": obs.get("vertex", {}).get("missing"),
                           "missing_centers": obs.get("center", {}).get("missing"),
                           "extra_vertices": obs.get("vertex", {}).get("extra"),
                           "extra_centers": obs.get("center", {}).get("extra"),
                           "matrix_steps": pred.get("work_counts", {}).get("matrix_steps"),
                           "accepted_steps": sum(pred.get("stage_counts", {}).get(k, {}).get("accepted_steps", 0)
                                                 for k in ("coarse", "strict")),
                           "rejected_steps": sum(pred.get("stage_counts", {}).get(k, {}).get("rejected_steps", 0)
                                                 for k in ("coarse", "strict")),
                           "diagnostic_adjust_only_ms": row["diagnostic_adjust_only_times"]["total_ms"]}
                rows.append(row_out)
    if rows:
        with (ART / "quality_per_frame.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    summary = {}
    for dataset in sorted(set(r["dataset"] for r in rows)):
        summary[dataset] = {}
        for variant in sorted(set(r["variant"] for r in rows if r["dataset"] == dataset)):
            part = [r for r in rows if r["dataset"] == dataset and r["variant"] == variant]
            summary[dataset][variant] = {"n": len(part), "top1": sum(r["top1"] for r in part),
                                         "top16": sum(r["top16"] for r in part),
                                         "empty": sum(r["empty"] for r in part),
                                         "shortfall": sum(r["shortfall"] for r in part)}
    save_json(ART / "quality_summary.json", summary)
    return summary


def _judge_shared(prediction: dict, truth: dict, oracle):
    """Byte-for-byte equivalent schema to judge_until_hit, sharing its MemoJudge."""
    outcomes = []
    for c in prediction["candidates"][:16]:
        row = oracle({"candidates": [c]})["candidates"][0]
        outcomes.append(row)
        if row["pass_all"]:
            break
    return {"frame_key": truth["frame_key"],
            "top1": bool(outcomes and outcomes[0]["pass_all"]),
            "top16": any(r["pass_all"] for r in outcomes),
            "candidates": len(prediction["candidates"]),
            "checked_candidates": len(outcomes),
            "candidate_judgments": outcomes,
            "evaluation_note": "identical judge; stop after first success; failures fully evaluated"}


def _quality_worker(name: str, variants: tuple[str, ...], ids: list[int], worker: int):
    from tools.pose_mixed_joint.judge_cache import MemoJudge
    observations, gt, _ = dataset_rows(name)
    cache = load_cache(name)
    pipes = {variant: make_pipeline(variant) for variant in variants}
    folder = ART / "quality_shards" / name
    completed = 0
    for i in ids:
        target = folder / f"{i:05d}.json"
        if target.is_file():
            saved = json.loads(target.read_text(encoding="utf-8"))
            if (saved["frame_key"] != observations[i]["frame_key"] or
                    set(saved["rows"]) != set(variants)):
                raise RuntimeError(f"Stale or incomplete quality shard {target}")
            completed += 1
            continue
        oracle = MemoJudge(gt[i])
        rows = {}
        for variant, pipe in pipes.items():
            pred, selection, times = infer_from_starts(
                pipe, observations[i], cache[i]["starts"], cache[i]["selection"])
            judgment = _judge_shared(pred, gt[i], oracle)
            if completed < 2:
                independent = judge_until_hit(pred, gt[i])
                if judgment != independent:
                    raise RuntimeError(f"Shared judge differs at {name}:{i}:{variant}")
            rows[variant] = {"dataset": name, "frame_index": i,
                             "frame_key": observations[i]["frame_key"],
                             "variant": variant, "prediction": pred,
                             "selection": selection, "judgment": judgment,
                             "diagnostic_adjust_only_times": times}
        save_json(target, {"dataset": name, "frame_index": i,
                           "frame_key": observations[i]["frame_key"], "rows": rows})
        completed += 1
        if completed % 25 == 0:
            save_json(folder / f"worker_{worker}.json", {"worker": worker,
                     "completed": completed, "assigned": len(ids), "last_frame": i})
    return completed


def quality_parallel(name: str, variants: tuple[str, ...], workers: int = 2):
    observations, _, ids = dataset_rows(name)
    if not 1 <= workers <= 2:
        raise ValueError("Laptop quality jobs are limited to 2 workers")
    folder = ART / "quality_shards" / name
    folder.mkdir(parents=True, exist_ok=True)
    shards = [ids[k::workers] for k in range(workers)]
    status("running", step=f"quality_parallel_{name}", completed_frames=0,
           total_frames=len(ids), workers=workers, next_step="merge and check")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_quality_worker, name, variants, block, k)
                   for k, block in enumerate(shards)]
        for future in as_completed(futures):
            future.result()
    for i in ids:
        path = folder / f"{i:05d}.json"
        if not path.is_file():
            raise RuntimeError(f"Missing quality shard: {path}")
    target_folder = ART / "quality" / name
    target_folder.mkdir(parents=True, exist_ok=True)
    for variant in variants:
        target = target_folder / f"{variant}.jsonl"
        temp = target.with_suffix(".jsonl.tmp")
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            for i in ids:
                shard = json.loads((folder / f"{i:05d}.json").read_text(encoding="utf-8"))
                if shard["frame_key"] != observations[i]["frame_key"]:
                    raise RuntimeError(f"Wrong quality shard order at {i}")
                stream.write(json.dumps(shard["rows"][variant], ensure_ascii=False,
                                        allow_nan=False) + "\n")
        temp.replace(target)
        rows = read_jsonl(target)
        if len(rows) != len(ids) or [r["frame_index"] for r in rows] != ids:
            raise RuntimeError(f"Merged quality file incomplete: {target}")
    result = summarize_quality()
    status("running", step=f"quality_parallel_{name}_complete", completed_frames=len(ids),
           total_frames=len(ids), workers=workers, next_step="next phase")
    return result[name]


def audit_shared_judge(name: str = "val256"):
    """Re-evaluate a fixed spread of frames with the original standalone judge."""
    observations, gt, ids = dataset_rows(name)
    if name not in ("val256", "validation"):
        raise ValueError(name)
    lineage = sum((read_jsonl(V6 / f"inputs/067/validation/chunk_{j:03d}/error_lineage.jsonl")
                   for j in range(2)), [])
    shards = ART / "quality_shards" / name
    def miss(i):
        return sum(len(lineage[i]["kinds"][k]["missing_indices"])
                   for k in ("center", "vertex"))
    def extra(i):
        return sum(len(lineage[i]["kinds"][k]["extras"])
                   for k in ("center", "vertex"))
    def points(i):
        return len(observations[i]["vertices_xy"]) + len(observations[i]["centers_xy"])
    groups = {
        "few_points": [i for i in ids if points(i) <= 3],
        "missing": [i for i in ids if miss(i) > 0],
        "extra": [i for i in ids if extra(i) > 0],
        "near": [i for i in ids if lineage[i]["scene_generation"]["distance_sides"] < 10],
        "far": [i for i in ids if lineage[i]["scene_generation"]["distance_sides"] >= 10],
        "otherwise": list(ids),
    }
    chosen = []
    for group in list(groups.values())[:-1]:
        added = 0
        for i in group:
            if i not in chosen:
                chosen.append(i)
                added += 1
            if added >= 4:
                break
    for i in groups["otherwise"]:
        if len(chosen) >= 24:
            break
        if i not in chosen:
            chosen.append(i)
    if len(chosen) < 20:
        raise RuntimeError("Too few audit frames")
    rows = []
    for i in chosen:
        shard = json.loads((shards / f"{i:05d}.json").read_text(encoding="utf-8"))
        for variant, row in shard["rows"].items():
            old = judge_until_hit(row["prediction"], gt[i])
            same = old == row["judgment"]
            rows.append({"frame_index": i, "frame_key": observations[i]["frame_key"],
                         "variant": variant, "equal_every_field": same,
                         "top16": old["top16"], "points": points(i),
                         "missing": miss(i), "extra": extra(i),
                         "distance_sides": lineage[i]["scene_generation"]["distance_sides"]})
            if not same:
                save_json(ART / "shared_judge_audit.json", rows)
                raise RuntimeError(f"Judge cache differs at {name}:{i}:{variant}")
    # This validation split has no zero-observation frames. Check empty output
    # contract explicitly on two existing truths without altering any data.
    empty = []
    for i in chosen[:2]:
        from tools.pose_mixed_joint.judge_cache import MemoJudge
        oracle = MemoJudge(gt[i])
        expected = judge_until_hit({"candidates": []}, gt[i])
        actual = _judge_shared({"candidates": []}, gt[i], oracle)
        empty.append({"frame_index": i, "equal_every_field": expected == actual})
    if not all(r["equal_every_field"] for r in empty):
        raise RuntimeError("Empty-candidate judge differs")
    result = {"dataset": name, "frame_count": len(chosen),
              "variant_comparisons": len(rows), "all_equal": True,
              "available_groups": {k: len(v) for k, v in groups.items()},
              "selected_frame_indices": chosen, "rows": rows,
              "empty_candidate_contract": empty}
    save_json(ART / "shared_judge_audit.json", result)
    return result


def timing():
    existing = ART / "paired20_3runs.csv"
    summary_path = ART / "timing20_summary.json"
    if existing.is_file() and summary_path.is_file():
        with existing.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        expected = set(json.loads((ART / "timing20.json").read_text(encoding="utf-8"))["indices"])
        if len(rows) != 180 or set(int(row["frame_index"]) for row in rows) != expected:
            raise RuntimeError("Existing timing records incomplete or from wrong frames")
        return json.loads(summary_path.read_text(encoding="utf-8"))
    if os.getenv("OPENBLAS_NUM_THREADS") != "1" or os.getenv("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set single-thread environment before launching Python")
    import cv2
    cv2.setNumThreads(1)
    observations, _, allowed = dataset_rows("val200")
    ids = json.loads((ART / "timing20.json").read_text(encoding="utf-8"))["indices"]
    if ids != allowed[:20]:
        raise RuntimeError("Timing frame list differs from frozen VAL200")
    variants = ("R_full", "R_short", "M_short")
    pipes = {name: make_pipeline(name) for name in variants}
    for i in ids:
        for name in variants:
            pipes[name].infer(observations[i])
    rows = []
    for run in range(1, 4):
        order = variants[(run - 1) % 3:] + variants[:(run - 1) % 3]
        for i in ids:
            for name in order:
                pred, _, times = pipes[name].infer(observations[i])
                rows.append({"run": run, "frame_index": i, "frame_key": observations[i]["frame_key"],
                             "variant": name, **times,
                             "candidate_count": len(pred["candidates"]),
                             "matrix_steps": pred.get("work_counts", {}).get("matrix_steps", 0),
                             "accepted_steps": sum(pred.get("stage_counts", {}).get(k, {}).get("accepted_steps", 0)
                                                   for k in ("coarse", "strict")),
                             "rejected_steps": sum(pred.get("stage_counts", {}).get(k, {}).get("rejected_steps", 0)
                                                   for k in ("coarse", "strict"))})
        status("running", step="formal_timing20", completed_frames=run * len(ids),
               total_frames=3 * len(ids), next_step="report")
    with (ART / "paired20_3runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {name: {"p50_ms": float(np.percentile([r["total_ms"] for r in rows if r["variant"] == name], 50)),
                      "p95_ms": float(np.percentile([r["total_ms"] for r in rows if r["variant"] == name], 95))}
               for name in variants}
    save_json(ART / "timing20_summary.json", summary)
    return summary


def report():
    quality = json.loads((ART / "quality_val200_summary.json").read_text(encoding="utf-8"))
    times = json.loads((ART / "timing20_summary.json").read_text(encoding="utf-8"))
    rows = {name: read_jsonl(ART / f"quality/val200/{name}.jsonl")
            for name in ("R_full", "R_short", "M_short")}
    def delta(reference, candidate):
        base = {r["frame_key"]: bool(r["judgment"]["top16"]) for r in rows[reference]}
        new = {r["frame_key"]: bool(r["judgment"]["top16"]) for r in rows[candidate]}
        return {"gained": sorted(k for k in new if new[k] and not base[k]),
                "lost": sorted(k for k in new if not new[k] and base[k])}
    comparisons = {"dataset": "val200", "quality": quality, "timing20": times,
                   "M_short_vs_R_short": delta("R_short", "M_short"),
                   "M_short_vs_R_full": delta("R_full", "M_short"),
                   "R_short_vs_R_full": delta("R_full", "R_short")}
    save_json(ART / "comparison.json", comparisons)
    lines = ["# v0.7.1 对照结果", "", "固定200帧只从已完成的256帧逐帧结果中筛选，未再次推理或评分。", ""]
    for name, label in (("R_full", "原完整调整"), ("R_short", "无模型短调整"),
                        ("M_short", "小模型加短调整")):
        lines.append(f"- {label}：Top-16 {quality[name]['top16']}/200，Top-1 {quality[name]['top1']}/200；整帧计时 p95 {times[name]['p95_ms']:.2f} ms。")
    lines += ["", f"小模型相对同预算短调整净增加 {quality['M_short']['top16']-quality['R_short']['top16']:+d} 帧。",
              "合格线为至少151/200。计时包括从输入到Top-16的在线处理，不调用离线裁判。",
              "旧100帧、256帧和1000帧数字保留在旧文件，仅作历史记录。",
              "下一阶段请读取 comparison.json 和 quality/val200/*.jsonl 分析差异。", ""]
    (ART / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    status("complete", completed_frames=200, next_step="phase072 diagnosis")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("step", nargs="?", choices=("freeze", "timing", "report", "all"), default="all")
    args = parser.parse_args(argv)
    if args.step == "all":
        old_status = ART / "STATUS.json"
        required = (ART / "comparison.json", ART / "quality_val200_summary.json",
                    ART / "paired20_3runs.csv", ART / "REPORT.md")
        if old_status.is_file() and all(p.is_file() for p in required):
            if json.loads(old_status.read_text(encoding="utf-8")).get("status") == "complete":
                return
    with (ART / "commands.txt").open("a", encoding="utf-8") as stream:
        stream.write(" ".join(sys.argv) + "\n")
    if args.step in ("freeze", "all"):
        freeze_val200()
    if args.step in ("timing", "all"):
        timing()
    if args.step in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
