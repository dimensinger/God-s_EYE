"""Quality, coordinate and CPU timing checks for the optional v0.6.7 model."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from tools.pose_speedup_v041.full500 import judge_until_hit
from tools.pose_speedup_v05.baseline import (COORD_IDS, TIMING_IDS,
                                            canonical_reference_input, fixed_100)

from .composition_066 import Pipeline as DeterministicPipeline
from .dataset_067 import OUT as INPUT, WORK, allowed_to_generate, write_json
from .pipeline_067 import Pipeline


OUT = WORK / "artifacts" / "067" / "eval"
FINAL = WORK / "artifacts" / "066" / "final_config.json"
CHECKPOINT = WORK / "artifacts" / "067" / "model" / "best.pt"
DEV = WORK.parent / "research_pose_v041_20260927" / "inputs" / "size_trial500_d5_20_57mm_f1920"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def source(dataset: str) -> tuple[list[dict], list[dict], list[int]]:
    if dataset == "validation":
        folders = sorted((INPUT / "validation").glob("chunk_*"))
        if len(folders) != 2:
            raise RuntimeError("Expected both new validation chunks")
        obs = sum((read_jsonl(folder / "observations.jsonl") for folder in folders), [])
        gt = sum((read_jsonl(folder / "hidden_gt.jsonl") for folder in folders), [])
        ids = list(range(1000))
    else:
        obs = read_jsonl(DEV / "observations.jsonl")
        gt = read_jsonl(DEV / "hidden_gt.jsonl")
        ids = list(fixed_100()) if dataset == "dev100" else list(range(500))
    if len(obs) != len(gt) or any(o["frame_key"] != g["frame_key"] for o, g in zip(obs, gt)):
        raise RuntimeError("Observation/GT frame keys do not agree")
    if dataset == "validation" and len(obs) != 1000:
        raise RuntimeError("Expected 1000 validation frames")
    return obs, gt, ids


def quality(dataset: str, passes: int, start: int = 0,
            stop: int | None = None) -> None:
    allowed_to_generate()
    obs, gt, ids = source(dataset)
    if stop is None:
        stop = len(ids)
    if not 0 <= start < stop <= len(ids):
        raise ValueError("Invalid evaluation interval")
    full_run = start == 0 and stop == len(ids)
    pipe = Pipeline.from_files(FINAL, CHECKPOINT, passes)
    folder = OUT / f"{dataset}_pass{passes}"
    rows_dir = folder / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ordinal, i in enumerate(ids[start:stop], start + 1):
        path = rows_dir / f"{i:05d}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["frame_key"] != obs[i]["frame_key"]:
                raise RuntimeError(f"Stale result: {path}")
        else:
            prediction, selection, times = pipe.infer(obs[i])
            judgment = judge_until_hit(prediction, gt[i])
            row = {"frame_index": i, "frame_key": obs[i]["frame_key"],
                   "prediction": prediction, "selection": selection,
                   "judgment": judgment, "times": times}
            write_json(path, row)
        rows.append(row)
        if ordinal % 25 == 0:
            print(f"{dataset} pass{passes}: {ordinal}/{len(ids)}", flush=True)
    if not full_run:
        print(json.dumps({"dataset": dataset, "passes": passes,
                          "interval": [start, stop], "completed": len(rows),
                          "top16_in_interval": sum(bool(row["judgment"]["top16"])
                                                   for row in rows)}), flush=True)
        return
    summary = {"dataset": dataset, "passes": passes, "frames": len(ids),
               "top1": sum(bool(row["judgment"]["top1"]) for row in rows),
               "top16": sum(bool(row["judgment"]["top16"]) for row in rows),
               "empty": sum(not row["prediction"]["candidates"] for row in rows),
               "shortfall": sum(len(row["prediction"]["candidates"]) < 16 for row in rows),
               "model_suggestions": sum(row["prediction"].get("model_counts", {}).get(
                   "suggestions", 0) for row in rows),
               "model_accepted": sum(row["prediction"].get("model_counts", {}).get(
                   "accepted", 0) for row in rows)}
    times = np.asarray([row["times"]["total_ms"] for row in rows], float)
    summary["diagnostic_p50_ms"] = float(np.percentile(times, 50))
    summary["diagnostic_p95_ms"] = float(np.percentile(times, 95))
    if dataset.startswith("dev"):
        reference = read_jsonl(WORK / "artifacts" / "066" / "stages" /
                               "v065" / "results500.jsonl")
        baseline = {row["frame_key"]: bool(row["judgment"]["top16"]) for row in reference}
        passed = {row["frame_key"]: bool(row["judgment"]["top16"]) for row in rows}
        summary["gained_frame_keys"] = sorted(key for key, ok in passed.items()
                                               if ok and not baseline[key])
        summary["lost_frame_keys"] = sorted(key for key, ok in passed.items()
                                             if not ok and baseline[key])
    write_json(folder / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def timing(passes: int, paired: bool) -> None:
    if os.getenv("OPENBLAS_NUM_THREADS") != "1" or os.getenv("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set BLAS and OpenMP to one thread before process startup")
    import cv2
    cv2.setNumThreads(1)
    obs, _, _ = source("dev500")
    pipe = Pipeline.from_files(FINAL, CHECKPOINT, passes)
    old = DeterministicPipeline.from_final_config(FINAL) if paired else None
    ids = list(TIMING_IDS) if paired else list(range(500))
    for i in TIMING_IDS:
        pipe.infer(obs[i])
        if old is not None:
            old.infer(obs[i])
    rows = []
    for run in (1, 2, 3):
        for i in ids:
            order = ("old", "new") if (run + i) % 2 else ("new", "old")
            for variant in (order if paired else ("new",)):
                active = old if variant == "old" else pipe
                prediction, _, times = active.infer(obs[i])
                rows.append({"run": run, "frame_index": i, "variant": variant,
                             **{key: times[key] for key in
                                ("input_ms", "select_ms", "adjust_ms", "total_ms")},
                             "candidates": len(prediction["candidates"])})
            if (i + 1) % 50 == 0:
                print(f"timing run {run}: {i+1}/{len(ids)}", flush=True)
    folder = OUT / f"dev500_pass{passes}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("paired20_3runs.csv" if paired else "latency500_3runs.csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {"passes": passes, "paired": paired, "index_build_ms": pipe.index_build_ms,
               "excluded": ["file I/O", "GT judgment", "index build", "warmup"],
               "rounds": []}
    for run in (1, 2, 3):
        records = [r for r in rows if r["run"] == run and r["variant"] == "new"]
        summary["rounds"].append({key + "_p95_ms": float(np.percentile(
            [r[key + "_ms"] for r in records], 95))
            for key in ("total", "select", "adjust")})
    if paired:
        pair = {}
        for row in rows:
            pair.setdefault((row["run"], row["frame_index"]), {})[row["variant"]] = row
        ratios = [entry["new"]["total_ms"] / entry["old"]["total_ms"]
                  for entry in pair.values()]
        summary["median_new_old_ratio"] = float(np.median(ratios))
    write_json(folder / ("paired20_summary.json" if paired else "latency500_summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def coordinates(passes: int) -> None:
    from tools.pose_speedup_v05.check_canonical_input import coordinates as input_coordinates
    from tools.pose_speedup_v042.reference import adapt, affine, transformed
    from tools.pose_speedup_v041.refine import input_points
    obs, gt, _ = source("dev500")
    pipe = Pipeline.from_files(FINAL, CHECKPOINT, passes)
    transforms = (("half", affine(.5, .5), [640, 360]),
                  ("double", affine(2, 2), [2560, 1440]),
                  ("crop_pad", affine(1, 1, -100, 30), [1180, 750]))
    rows = []
    for i in COORD_IDS:
        original = obs[i]
        prediction, selection, _ = pipe.infer(original)
        original_data, original_state = input_points(canonical_reference_input(original))
        for name, matrix, size in transforms:
            changed = adapt(transformed(original, matrix, size), matrix)
            new_prediction, new_selection, _ = pipe.infer(changed)
            new_data, new_state = input_points(canonical_reference_input(changed))
            error = float(np.max(np.abs(input_coordinates(
                canonical_reference_input(original)) - input_coordinates(
                canonical_reference_input(changed))), initial=0.))
            consumed_equal = (original_state == new_state and all(
                np.array_equal(original_data[key], new_data[key])
                for key in ("xy", "kind", "weight", "K", "roi")))
            template_equal = selection["template_ids"] == new_selection["template_ids"]
            a, b = prediction["candidates"], new_prediction["candidates"]
            parameters = lambda c: c["rvec"] + c["tvec"] + [c["theta1_deg"], c["theta2_deg"]]
            difference = (max((max(abs(float(x)-float(y)) for x, y in
                                   zip(parameters(c), parameters(d)))
                               for c, d in zip(a, b)), default=0.)
                          if len(a) == len(b) else float("inf"))
            rows.append({"frame": i, "transform": name, "input_error_px": error,
                         "same_consumed": consumed_equal, "template_ids_equal": template_equal,
                         "candidate_count_equal": len(a) == len(b),
                         "max_parameter_difference": difference,
                         "pass": bool(consumed_equal and template_equal and
                                      error <= 1e-8 and len(a) == len(b) and difference <= 1e-6)})
    folder = OUT / f"dev500_pass{passes}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "coordinates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    write_json(folder / "coordinate_summary.json",
               {"n": len(rows), "passed": sum(row["pass"] for row in rows)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("validation", "dev100", "dev500",
                                          "paired20", "timing500", "coordinates"))
    parser.add_argument("--passes", type=int, choices=(1, 2), required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    if args.mode in ("validation", "dev100", "dev500"):
        quality(args.mode, args.passes, args.start, args.stop)
    elif args.mode in ("paired20", "timing500"):
        timing(args.passes, args.mode == "paired20")
    else:
        coordinates(args.passes)


if __name__ == "__main__":
    main()
