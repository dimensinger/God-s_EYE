"""Finite adjustment-budget experiment for v0.7.3.

Quality replays the frozen observation-only starts.  Timing calls the full
online pipeline, including selection.  Neither path uses GT in inference.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import WORK, dataset_rows, infer_from_starts, make_pipeline, read_jsonl
from .phase073_budget import BASIC_BUDGETS, REMATCH_BUDGETS, Budget, passes_threshold, pose_config

ART = WORK / "artifacts" / "073"
STARTS = WORK / "artifacts" / "071" / "starts"
ALL_BUDGETS = {item.name: item for item in BASIC_BUDGETS + REMATCH_BUDGETS}


def reuse_short_quality(name: str) -> None:
    """Use the exact 071 per-frame R2/M2 judgments without evaluating GT."""
    source_name = {"R2": "R_short", "M2": "M_short"}.get(name)
    if source_name is None:
        raise ValueError("Only R2 and M2 have frozen 071 quality records")
    observations, _, ids = dataset_rows("val200")
    source = WORK / "artifacts/071/quality/val200" / f"{source_name}.jsonl"
    if not source.is_file():
        raise FileNotFoundError(f"Wait for 071 VAL200 filtering: {source}")
    previous = {int(row["frame_index"]): row for row in read_jsonl(source)}
    if set(previous) != set(ids):
        raise RuntimeError(f"Incomplete 071 VAL200 result: {source}")
    folder = ART / "rows" / name / "val200"
    folder.mkdir(parents=True, exist_ok=True)
    for i in ids:
        old = previous[i]
        if old["frame_key"] != observations[i]["frame_key"]:
            raise RuntimeError(f"071 frame key mismatch: {i}")
        row = dict(dataset="val200", variant=name, frame_index=i,
                   frame_key=old["frame_key"], top1=bool(old["judgment"]["top1"]),
                   top16=bool(old["judgment"]["top16"]),
                   candidates=len(old["prediction"]["candidates"]),
                   stage_counts=old["prediction"].get("stage_counts", {}).get("strict", {}),
                   model_counts=old["prediction"].get("model_counts", {}),
                   replay_adjust_ms=old["diagnostic_adjust_only_times"]["adjust_ms"],
                   selection_template_ids=old["selection"].get("template_ids", []),
                   quality_source=str(source))
        write_json(folder / f"{i:05d}.json", row)
    summarize(ALL_BUDGETS[name], "val200")


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                  allow_nan=False), encoding="utf-8")
    pending.replace(path)


def configured_pipeline(budget: Budget):
    pipe = make_pipeline("M_short" if budget.model else "R_short")
    pipe.short_cfg = pose_config(pipe.short_cfg, budget)
    return pipe


def cached_starts(dataset: str) -> dict[int, dict]:
    name = "val256" if dataset == "val200" else dataset
    path = STARTS / f"{name}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Phase 071 start cache missing: {path}")
    rows = read_jsonl(path)
    result = {int(row["frame_index"]): row for row in rows}
    if len(result) != len(rows):
        raise RuntimeError(f"Duplicate frame index in {path}")
    return result


def quality(budget: Budget, dataset: str, begin: int = 0,
            end: int | None = None) -> None:
    from tools.pose_speedup_v041.full500 import judge_until_hit

    if dataset != "val200":
        raise ValueError("Phase 073 quality is restricted to the frozen VAL200")
    if budget.name in ("R2", "M2"):
        raise RuntimeError("Reuse phase 071 quality with mode 'reuse'; do not rescore R2/M2")
    observations, gt, ids = dataset_rows("val200")
    if len(ids) != 200 or len(set(ids)) != 200:
        raise RuntimeError("VAL200 manifest must have exactly 200 unique frames")
    if end is None:
        end = len(ids)
    if not 0 <= begin < end <= len(ids):
        raise ValueError("Invalid selected-index interval")
    cache = cached_starts(dataset)
    pipe = configured_pipeline(budget)
    folder = ART / "rows" / budget.name / dataset
    folder.mkdir(parents=True, exist_ok=True)
    for ordinal in range(begin, end):
        i = ids[ordinal]
        path = folder / f"{i:05d}.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["frame_key"] != observations[i]["frame_key"]:
                raise RuntimeError(f"Stale row: {path}")
            continue
        if i not in cache or cache[i]["frame_key"] != observations[i]["frame_key"]:
            raise RuntimeError(f"Start cache mismatch: {dataset} frame {i}")
        starts = [np.asarray(q, dtype=float) for q in cache[i]["starts"]]
        prediction, selection, timings = infer_from_starts(
            pipe, observations[i], starts, cache[i].get("selection"))
        judgment = judge_until_hit(prediction, gt[i])
        counts = prediction.get("stage_counts", {}).get("strict", {})
        row = dict(dataset=dataset, variant=budget.name, frame_index=i,
                   frame_key=observations[i]["frame_key"],
                   top1=bool(judgment["top1"]), top16=bool(judgment["top16"]),
                   candidates=len(prediction["candidates"]),
                   stage_counts=counts, model_counts=prediction.get("model_counts", {}),
                   replay_adjust_ms=timings["adjust_ms"],
                   selection_template_ids=selection.get("template_ids", []))
        write_json(path, row)
        if (ordinal + 1) % 25 == 0:
            print(f"{budget.name} {dataset}: {ordinal + 1}/{len(ids)}", flush=True)
    print(json.dumps(dict(variant=budget.name, dataset=dataset,
                          completed=end-begin), ensure_ascii=False), flush=True)


def summarize(budget: Budget, dataset: str) -> dict:
    if dataset != "val200":
        raise ValueError("Phase 073 summary is restricted to VAL200")
    observations, _, ids = dataset_rows("val200")
    folder = ART / "rows" / budget.name / dataset
    rows = []
    for i in ids:
        path = folder / f"{i:05d}.json"
        if not path.is_file():
            raise RuntimeError(f"Incomplete {budget.name}/{dataset}: missing {i}")
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["frame_key"] != observations[i]["frame_key"]:
            raise RuntimeError(f"Stale {budget.name}/{dataset}: {i}")
        rows.append(row)
    stage = [row["stage_counts"] for row in rows]
    keys = ("matrix_steps", "accepted_steps", "rejected_steps",
            "invalid_trials", "matching_evaluations", "outer_updates",
            "geometry_evaluations", "boundary_fallbacks")
    total = {key: sum(int(item.get(key, 0)) for item in stage) for key in keys}
    out = dict(dataset=dataset, variant=budget.name, frames=len(rows),
               top1=sum(row["top1"] for row in rows),
               top16=sum(row["top16"] for row in rows),
               passed_quality=passes_threshold(sum(row["top16"] for row in rows), len(rows)),
               empty=sum(not row["candidates"] for row in rows),
               shortfall=sum(row["candidates"] < 16 for row in rows),
               total_counts=total,
               replay_adjust_p95_ms=float(np.percentile(
                   [row["replay_adjust_ms"] for row in rows], 95)),
               replay_time_is_formal=False)
    write_json(ART / "summaries" / f"{budget.name}_{dataset}.json", out)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def timing(names: list[str], rounds: int = 3) -> None:
    if os.getenv("OPENBLAS_NUM_THREADS") != "1" or os.getenv("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1 before process start")
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    observations, _, allowed = dataset_rows("val200")
    manifest = json.loads((WORK / "artifacts/071/timing20.json").read_text(encoding="utf-8"))
    ids = [int(i) for i in manifest["indices"]]
    if len(ids) != 20 or len(set(ids)) != 20 or not set(ids) <= set(allowed):
        raise RuntimeError("Timing20 must contain 20 unique VAL200 indices")
    if [observations[i]["frame_key"] for i in ids] != sorted(
            observations[i]["frame_key"] for i in ids):
        raise RuntimeError("Timing20 frame keys must be ordered")
    pipes = {name: (make_pipeline("R_full") if name == "R_full" else
                    configured_pipeline(ALL_BUDGETS[name])) for name in names}
    # Warm every variant on every timing frame.  This excludes first-use work.
    for i in ids:
        for pipe in pipes.values():
            pipe.infer(observations[i])
    records = []
    for run in range(1, rounds + 1):
        for i in ids:
            order = names[(run + i) % len(names):] + names[:(run + i) % len(names)]
            for name in order:
                begun = perf_counter()
                prediction, _, reported = pipes[name].infer(observations[i])
                external_ms = (perf_counter() - begun) * 1000
                records.append(dict(run=run, frame_index=i,
                                    frame_key=observations[i]["frame_key"],
                                    variant=name, total_ms=reported["total_ms"],
                                    external_ms=external_ms,
                                    select_ms=reported["select_ms"],
                                    adjust_ms=reported["adjust_ms"],
                                    candidates=len(prediction["candidates"])))
        print(f"timing round {run}/{rounds} complete", flush=True)
    # Reuse the already measured full reference on the same frozen 20 frames.
    # It is identified as historical timing in the final report, since its
    # three rounds occurred in an earlier otherwise idle CPU window.
    reference_path = WORK / "artifacts/071/paired20_3runs.csv"
    with reference_path.open(newline="", encoding="utf-8") as stream:
        baseline = [row for row in csv.DictReader(stream) if row["variant"] == "R_full"]
    if len(baseline) != 60 or any(
            sorted(int(row["frame_index"]) for row in baseline if int(row["run"]) == run)
            != sorted(ids) for run in (1, 2, 3)):
        raise RuntimeError("Incomplete reused R_full timing on the frozen 20 frames")
    for row in baseline:
        records.append(dict(run=int(row["run"]), frame_index=int(row["frame_index"]),
                            frame_key=row["frame_key"], variant="R_full",
                            total_ms=float(row["total_ms"]), external_ms="",
                            select_ms=float(row["select_ms"]),
                            adjust_ms=float(row["adjust_ms"]),
                            candidates=int(row["candidate_count"])))
    path = ART / "paired20_3runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {name: dict(rounds=[float(np.percentile(
        [row["total_ms"] for row in records if row["variant"] == name
         and row["run"] == run], 95)) for run in range(1, rounds+1)])
               for name in list(names) + ["R_full"]}
    for item in summary.values():
        item["median_round_p95_ms"] = float(np.median(item["rounds"]))
    write_json(ART / "paired20_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("reuse", "quality", "summarize", "timing"))
    parser.add_argument("--variant", choices=tuple(ALL_BUDGETS))
    parser.add_argument("--dataset", choices=("val200",))
    parser.add_argument("--begin", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--variants", nargs="+", choices=("R_full",) + tuple(ALL_BUDGETS))
    args = parser.parse_args()
    if args.mode == "reuse":
        if args.variant not in ("R2", "M2"):
            parser.error("reuse requires --variant R2 or M2")
        reuse_short_quality(args.variant)
    elif args.mode in ("quality", "summarize"):
        if args.variant is None or args.dataset is None:
            parser.error("quality/summarize require --variant and --dataset")
        if args.mode == "quality":
            quality(ALL_BUDGETS[args.variant], args.dataset, args.begin, args.end)
        else:
            summarize(ALL_BUDGETS[args.variant], args.dataset)
    else:
        if not args.variants:
            parser.error("timing requires --variants")
        timing(args.variants)


if __name__ == "__main__":
    main()
