"""Run G0 on fixed diagnostic observations, then judge saved predictions offline."""
from __future__ import annotations

import argparse
import collections
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .g0 import LIMITS, predict
from .phase00 import LEGACY, ROOT, lines

BASE = ROOT / "artifacts/pose_speedup_v03/20260925_run001/phase02"
G1_LIMITS = dict(LIMITS, proposals=256)
DATA = LEGACY / "artifacts/pose_mixed_joint_v1/20260923_run001/p1/A11"
REF = LEGACY / "artifacts/pose_speedup_v02/20260924_run001/visibility_prepared/diag64/results.jsonl"


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def worker(task):
    record, limits = task
    try:
        return dict(frame_key=record["frame_key"], prediction=predict(record, limits), error=None)
    except Exception as exc:
        return dict(frame_key=record["frame_key"], prediction=None,
                    error=dict(type=type(exc).__name__, message=str(exc)))


def run_predict(workers, variant):
    run = BASE / variant
    limits = LIMITS if variant == "G0" else G1_LIMITS
    records = list(lines(DATA / "observations.jsonl"))
    assert len(records) == 64 and len({x["frame_key"] for x in records}) == 64
    run.mkdir(parents=True, exist_ok=True)
    dump(run / "config.json", dict(version=variant, parent="C9", reference="R_work",
                                  only_change="bounded existing geometry search",
                                  limits=limits, frames=[x["frame_key"] for x in records],
                                  prediction_input=str(DATA / "observations.jsonl"),
                                  offline_truth=str(DATA / "hidden_gt.jsonl")))
    rows = {}
    folder = run / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    for path in folder.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        rows[row["frame_key"]] = row
    remaining = [x for x in records if x["frame_key"] not in rows]
    started = time.perf_counter()
    dump(run / "status.json", dict(stage="PREDICT", completed=len(rows), total=64))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, (record, limits)): i for i, record in enumerate(records) if record in remaining}
        for future in as_completed(futures):
            index = futures[future]
            row = future.result()
            rows[row["frame_key"]] = row
            dump(folder / f"{index:04d}.json", row)
            dump(run / "status.json", dict(stage="PREDICT", completed=len(rows), total=64,
                                           elapsed_s=time.perf_counter()-started))
            if len(rows) % 8 == 0:
                print(f"{variant} predicted {len(rows)}/64", flush=True)
    if len(rows) != 64:
        raise RuntimeError("Incomplete predictions")
    dump(run / "status.json", dict(stage="PREDICT_COMPLETE", completed=64, total=64,
                                   errors=sum(x["error"] is not None for x in rows.values())))


def offline_worker(task):
    row, truth, reference = task
    from tools.pose_mixed_joint.judge_cache import MemoJudge
    from tools.pose_speedup_v02.coverage_tolerance import compare
    prediction = row["prediction"]
    if prediction is None:
        return dict(frame_key=row["frame_key"], error=row["error"],
                    top16_hit=False, top1_hit=False,
                    comparison=compare(reference, {}, execution_ok=False))
    judge = MemoJudge(truth)
    candidates = []
    first_rank = None
    for candidate in prediction["candidates"]:
        outcome = judge(dict(candidates=[candidate]))
        item = outcome["candidates"][0]
        candidates.append(item)
        if first_rank is None and item["pass_all"]:
            first_rank = candidate["rank"]
    new = dict(candidates=candidates, top16_hit=first_rank is not None,
               first_hit_rank=first_rank)
    return dict(frame_key=row["frame_key"], error=None,
                top16_hit=new["top16_hit"], top1_hit=first_rank == 1,
                reference_hit=reference["top16_hit"],
                comparison=compare(reference, new),
                top1_comparison=compare(reference, new, top1=True),
                candidate_count=len(candidates),
                judge_renders=judge.renders,
                prediction_ms=prediction["timings"]["total_ms"],
                work_remaining=prediction["work_remaining"],
                roi_runs=prediction["roi_runs"])


def run_assess(workers, variant):
    run = BASE / variant
    records = list(lines(DATA / "observations.jsonl"))
    truths = {x["frame_key"]: x for x in lines(DATA / "hidden_gt.jsonl")}
    refs = {x["frame_key"]: x["reference_judge"] for x in lines(REF)}
    source = [json.loads((run / "predictions" / f"{i:04d}.json").read_text(encoding="utf-8"))
              for i in range(len(records))]
    if any(x["frame_key"] not in truths or x["frame_key"] not in refs for x in source):
        raise RuntimeError("Prediction, truth, and reference keys differ")
    folder = run / "judgments"
    folder.mkdir(exist_ok=True)
    done = {}
    for path in folder.glob("*.json"):
        x = json.loads(path.read_text(encoding="utf-8"))
        done[x["frame_key"]] = x
    tasks = [(index, x, truths[x["frame_key"]], refs[x["frame_key"]])
             for index, x in enumerate(source) if x["frame_key"] not in done]
    dump(run / "status.json", dict(stage="ASSESS", completed=len(done), total=64))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(offline_worker, (x, truth, ref)): index
                   for index, x, truth, ref in tasks}
        for future in as_completed(futures):
            result = future.result()
            done[result["frame_key"]] = result
            dump(folder / f"{futures[future]:04d}.json", result)
            dump(run / "status.json", dict(stage="ASSESS", completed=len(done), total=64))
            if len(done) % 8 == 0:
                print(f"{variant} judged {len(done)}/64", flush=True)
    ordered = [done[x["frame_key"]] for x in records]
    with (run / "results.jsonl").open("w", encoding="utf-8") as stream:
        for x in ordered:
            stream.write(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n")
    successes = sum(x["top16_hit"] for x in ordered)
    failures = [x["frame_key"] for x in ordered if x["comparison"]["acceptable"] is False]
    unresolved = [x["frame_key"] for x in ordered if x["comparison"]["acceptable"] is None]
    times = [x["prediction_ms"] for x in ordered if x.get("prediction_ms") is not None]
    summary = dict(frames=64, strict_top16=successes,
                   strict_top1=sum(x["top1_hit"] for x in ordered),
                   reference_top16=sum(x.get("reference_hit", False) for x in ordered),
                   unacceptable=failures, unresolved=unresolved,
                   errors=[x["frame_key"] for x in ordered if x["error"]],
                   recorded_prediction_median_ms=float(np.median(times)),
                   recorded_prediction_p95_ms=float(np.percentile(times, 95)),
                   timing_note="Per-call times under concurrent 64-frame execution; independent single-process 12-frame timing is required")
    dump(run / "summary.json", summary)
    dump(run / "status.json", dict(stage="COMPLETE", **summary))
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["predict", "assess"])
    parser.add_argument("--variant", choices=["G0", "G1"], default="G0")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "predict": run_predict(args.workers, args.variant)
    else: run_assess(args.workers, args.variant)


if __name__ == "__main__":
    main()
