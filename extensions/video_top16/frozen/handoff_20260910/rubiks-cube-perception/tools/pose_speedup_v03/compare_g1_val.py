"""Same 64 validation observations for the geometry-only comparison."""
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .g0 import predict
from .run_g0 import G1_LIMITS
from .l0_retrieval import RUN
from .phase00 import lines

DATA = RUN / "validation256"
OUT = RUN / "validation64_g1"


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n")


def worker(record):
    try:
        return dict(frame_key=record["frame_key"], prediction=predict(record, G1_LIMITS), error=None)
    except Exception as exc:
        return dict(frame_key=record["frame_key"], prediction=None,
                    error=dict(type=type(exc).__name__, message=str(exc)))


def judge(task):
    row, truth = task
    from tools.pose_mixed_joint.judge_cache import MemoJudge
    if row["prediction"] is None:
        return dict(frame_key=row["frame_key"], hit=False, error=row["error"])
    oracle = MemoJudge(truth)
    hits = [oracle(dict(candidates=[c]))["candidates"][0]["pass_all"]
            for c in row["prediction"]["candidates"]]
    return dict(frame_key=row["frame_key"], hit=any(hits), top1_hit=bool(hits and hits[0]),
                pose_ms=row["prediction"]["timings"]["total_ms"],
                candidates=len(hits), error=None)


def main():
    observations = list(lines(DATA / "observations.jsonl"))[:64]
    truths = {x["frame_key"]: x for x in lines(DATA / "hidden_gt.jsonl")}
    if len(observations) != 64:
        raise RuntimeError("Validation set unavailable")
    predictions = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(worker, x): i for i, x in enumerate(observations)}
        for future in as_completed(futures):
            row = future.result()
            predictions[row["frame_key"]] = row
            dump(OUT / "predictions" / f"{futures[future]:04d}.json", row)
    evaluated = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(judge, (predictions[x["frame_key"]], truths[x["frame_key"]])): i
                   for i, x in enumerate(observations)}
        for future in as_completed(futures):
            row = future.result()
            evaluated[row["frame_key"]] = row
            dump(OUT / "judgments" / f"{futures[future]:04d}.json", row)
    ordered = [evaluated[x["frame_key"]] for x in observations]
    times = [x["pose_ms"] for x in ordered if "pose_ms" in x]
    summary = dict(frames=64, strict_top16=sum(x["hit"] for x in ordered),
                   strict_top1=sum(x.get("top1_hit", False) for x in ordered),
                   errors=[x["frame_key"] for x in ordered if x["error"]],
                   median_pose_ms=float(np.median(times)),
                   p95_pose_ms=float(np.percentile(times, 95)),
                   timing_note="Concurrent execution, quality comparison only")
    dump(OUT / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
