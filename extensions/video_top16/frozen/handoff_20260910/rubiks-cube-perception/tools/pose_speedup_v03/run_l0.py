"""Independent L0 validation: prediction and truth evaluation are separate steps."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .l0_retrieval import Index, RUN
from .l0_solver import predict
from .phase00 import lines

DATA = RUN / "validation256"
OUT = RUN / "validation64"
INDEX = None


def init_predict():
    global INDEX
    INDEX = Index(RUN / "index.npz")


def worker(record):
    try:
        return dict(frame_key=record["frame_key"], prediction=predict(record, INDEX), error=None)
    except Exception as exc:
        return dict(frame_key=record["frame_key"], prediction=None,
                    error=dict(type=type(exc).__name__, message=str(exc)))


def assess(task):
    row, truth = task
    from tools.pose_mixed_joint.judge_cache import MemoJudge
    if row["prediction"] is None:
        return dict(frame_key=row["frame_key"], hit=False, error=row["error"])
    judge = MemoJudge(truth)
    passing = []
    for candidate in row["prediction"]["candidates"]:
        outcome = judge(dict(candidates=[candidate]))
        passing.append(outcome["candidates"][0]["pass_all"])
    return dict(frame_key=row["frame_key"], hit=any(passing), top1_hit=bool(passing and passing[0]),
                candidates=len(passing), pose_ms=row["prediction"]["timings"]["total_ms"],
                source="L0_retrieval", error=None)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n",
                    encoding="utf-8")


def run_prediction(workers):
    records = list(lines(DATA / "observations.jsonl"))[:64]
    if len(records) != 64:
        raise RuntimeError("Validation data unavailable")
    folder = OUT / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    completed = {x["frame_key"] for x in (json.loads(p.read_text()) for p in folder.glob("*.json"))}
    with ProcessPoolExecutor(max_workers=workers, initializer=init_predict) as pool:
        futures = {pool.submit(worker, record): i for i, record in enumerate(records)
                   if record["frame_key"] not in completed}
        for future in as_completed(futures):
            index = futures[future]
            row = future.result()
            dump(folder / f"{index:04d}.json", row)
            completed.add(row["frame_key"])
            dump(OUT / "status.json", dict(stage="PREDICT", completed=len(completed), total=64))
    dump(OUT / "status.json", dict(stage="PREDICT_COMPLETE", completed=64, total=64))


def run_assess(workers):
    records = list(lines(DATA / "observations.jsonl"))[:64]
    truths = {x["frame_key"]: x for x in lines(DATA / "hidden_gt.jsonl")}
    input_rows = [json.loads((OUT / "predictions" / f"{i:04d}.json").read_text())
                  for i in range(64)]
    folder = OUT / "judgments"
    folder.mkdir(exist_ok=True)
    done = {x["frame_key"]: x for x in (json.loads(p.read_text()) for p in folder.glob("*.json"))}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(assess, (row, truths[row["frame_key"]])): i
                   for i, row in enumerate(input_rows) if row["frame_key"] not in done}
        for future in as_completed(futures):
            result = future.result()
            done[result["frame_key"]] = result
            dump(folder / f"{futures[future]:04d}.json", result)
            dump(OUT / "status.json", dict(stage="ASSESS", completed=len(done), total=64))
    ordered = [done[x["frame_key"]] for x in records]
    times = [x["pose_ms"] for x in ordered if "pose_ms" in x]
    summary = dict(frames=64, strict_top16=sum(x["hit"] for x in ordered),
                   strict_top1=sum(x.get("top1_hit", False) for x in ordered),
                   errors=[x["frame_key"] for x in ordered if x["error"]],
                   median_pose_ms=float(np.median(times)),
                   p95_pose_ms=float(np.percentile(times, 95)),
                   timing_note="Concurrent execution, not accepted as single-process latency")
    dump(OUT / "summary.json", summary)
    dump(OUT / "status.json", dict(stage="COMPLETE", **summary))
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["predict", "assess"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "predict": run_prediction(args.workers)
    else: run_assess(args.workers)


if __name__ == "__main__":
    main()
