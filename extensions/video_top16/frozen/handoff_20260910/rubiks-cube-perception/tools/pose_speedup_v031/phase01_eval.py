"""Paired A0/L0 development quality with separate prediction and GT judging."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import hashlib
import time
import numpy as np

from tools.pose_speedup_v03.l0_retrieval import Index
from tools.pose_speedup_v03 import l0_solver
from tools.pose_speedup_v03.phase00 import lines
from tools.pose_mixed_joint.judge_cache import MemoJudge
from .phase00 import INDEX, VALID
from .phase01 import OUT, write

OLD = None
NEW = None


def init():
    global OLD, NEW
    OLD = Index(INDEX)
    NEW = Index(OUT / "index.npz")


def predict_traced(record, index):
    """Instrument the existing solver without changing its choices or limits."""
    events = []
    stage_ms = dict(full_checks=0., refinements=0., selection=0., final_guard=0.)
    original_item = l0_solver._item
    original_refine = l0_solver.refine_mixed_state
    original_select = l0_solver.select
    original_filter = l0_solver.SurfaceGuard.filter
    def identity(q):
        return hashlib.sha1(np.ascontiguousarray(q).view(np.uint8)).hexdigest()[:16]
    def logged_item(q, v, c, K, g, source, source_key):
        start = time.perf_counter()
        try:
            item = original_item(q,v,c,K,g,source,source_key)
            events.append(dict(stage="full_check", accepted=True, source=source,
                               source_key=source_key, candidate_id=identity(item["q"]),
                               q=item["q"].tolist(), cost=float(item["cost"])))
            return item
        except Exception as exc:
            events.append(dict(stage="full_check", accepted=False, source=source,
                               source_key=source_key, reason=type(exc).__name__))
            raise
        finally:
            stage_ms["full_checks"] += 1000*(time.perf_counter()-start)
    def logged_refine(*args, **kwargs):
        start = time.perf_counter()
        try:
            result = original_refine(*args, **kwargs)
            events.append(dict(stage="refinement", candidate_id=identity(result["q"]),
                               q=result["q"].tolist(), legal=bool(result["legal"]),
                               changed=bool(result["changed"]),
                               evaluations=int(result["objective_evaluations"])))
            return result
        except Exception as exc:
            events.append(dict(stage="refinement", error=type(exc).__name__))
            raise
        finally:
            stage_ms["refinements"] += 1000*(time.perf_counter()-start)
    def logged_select(pool):
        start = time.perf_counter()
        try:
            events.append(dict(stage="pre_selection_pool", candidate_ids=[identity(x["q"]) for x in pool],
                               candidates=[dict(candidate_id=identity(x["q"]),q=x["q"].tolist(),
                                                source=x["source"],source_key=x["source_key"],
                                                cost=float(x["cost"])) for x in pool]))
            selected = original_select(pool)
            events.append(dict(stage="post_selection", candidate_ids=[x["candidate_id"] for x in selected]))
            return selected
        finally:
            stage_ms["selection"] += 1000*(time.perf_counter()-start)
    def logged_filter(self, candidates, stage):
        start = time.perf_counter()
        try:
            retained = original_filter(self,candidates,stage)
            events.append(dict(stage="final_guard", input_ids=[x["candidate_id"] for x in candidates],
                               retained_ids=[x["candidate_id"] for x in retained]))
            return retained
        finally:
            stage_ms["final_guard"] += 1000*(time.perf_counter()-start)
    l0_solver._item = logged_item
    l0_solver.refine_mixed_state = logged_refine
    l0_solver.select = logged_select
    l0_solver.SurfaceGuard.filter = logged_filter
    try:
        result = l0_solver.predict(record,index)
    finally:
        l0_solver._item = original_item
        l0_solver.refine_mixed_state = original_refine
        l0_solver.select = original_select
        l0_solver.SurfaceGuard.filter = original_filter
    stage_ms["retrieval_and_other"] = max(0.,result["timings"]["total_ms"]-sum(stage_ms.values()))
    return result,events,stage_ms


def compute(pair):
    number, record = pair
    out = []
    for name, index in (("old_L0", OLD), ("A0", NEW)):
        try:
            proposals = index.propose(record, top=4)
            trace = []
            original_item = l0_solver._item
            original_refine = l0_solver.refine_mixed_state
            def logged_item(q, v, c, K, g, source, source_key):
                try:
                    item = original_item(q, v, c, K, g, source, source_key)
                    trace.append(dict(stage="checked_candidate", source=source,
                                      source_key=source_key, q=item["q"].tolist(),
                                      cost=float(item["cost"]), accepted=True))
                    return item
                except Exception as exc:
                    trace.append(dict(stage="checked_candidate", source=source,
                                      source_key=source_key, accepted=False,
                                      error=type(exc).__name__))
                    raise
            def logged_refine(*args, **kwargs):
                result = original_refine(*args, **kwargs)
                trace.append(dict(stage="refinement", q=result["q"].tolist(),
                                  legal=bool(result["legal"]), changed=bool(result["changed"]),
                                  evaluations=int(result["objective_evaluations"])))
                return result
            l0_solver._item = logged_item
            l0_solver.refine_mixed_state = logged_refine
            try:
                result = l0_solver.predict(record, index)
            finally:
                l0_solver._item = original_item
                l0_solver.refine_mixed_state = original_refine
            out.append(dict(frame_index=number, frame_key=record["frame_key"],
                            variant=name, proposals=proposals, candidate_trace=trace,
                            prediction=result, error=None))
        except Exception as exc:
            out.append(dict(frame_index=number, frame_key=record["frame_key"],
                            variant=name, proposals=[], prediction=None,
                            error=dict(type=type(exc).__name__, message=str(exc))))
    return out


def judge(task):
    row, truth = task
    if row["prediction"] is None:
        return dict(frame_key=row["frame_key"], variant=row["variant"],
                    error=row["error"], top1=False, top16=False, candidates=0)
    oracle = MemoJudge(truth)
    outcomes = []
    for candidate in row["prediction"]["candidates"]:
        results = oracle(dict(candidates=[candidate]))
        outcomes.append(results["candidates"][0])
    return dict(frame_key=row["frame_key"], variant=row["variant"],
                top1=bool(outcomes and outcomes[0]["pass_all"]),
                top16=any(x["pass_all"] for x in outcomes),
                candidates=len(outcomes), candidate_judgments=outcomes,
                error=None, work_counts=row["prediction"].get("work_counts"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("predict", "judge"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    records = list(lines(VALID / "observations.jsonl"))[:64]
    if len(records) != 64:
        raise RuntimeError("Development set missing")
    if args.stage == "predict":
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
            futures = {pool.submit(compute, (i, r)): i for i, r in enumerate(records)}
            for future in as_completed(futures):
                for row in future.result():
                    write(OUT / "predictions" / row["variant"] / f"{row['frame_index']:04d}.json", row)
        return
    truths = {x["frame_key"]: x for x in lines(VALID / "hidden_gt.jsonl")}
    tasks = []
    for i, record in enumerate(records):
        for variant in ("old_L0", "A0"):
            path = OUT / "predictions" / variant / f"{i:04d}.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["frame_key"] != record["frame_key"]:
                raise RuntimeError("Prediction/input mismatch")
            tasks.append((i, variant, row, truths[record["frame_key"]]))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(judge, (row, truth)): (i, variant)
                   for i, variant, row, truth in tasks}
        for future in as_completed(futures):
            i, variant = futures[future]
            outcome = future.result()
            write(OUT / "judgments" / variant / f"{i:04d}.json", outcome)
            rows.append(outcome)
    old = {x["frame_key"]: x for x in rows if x["variant"] == "old_L0"}
    new = {x["frame_key"]: x for x in rows if x["variant"] == "A0"}
    write(OUT / "paired_quality.json", dict(
        frames=64,
        old_top16=sum(x["top16"] for x in old.values()),
        A0_top16=sum(x["top16"] for x in new.values()),
        old_top1=sum(x["top1"] for x in old.values()),
        A0_top1=sum(x["top1"] for x in new.values()),
        gained=[k for k in old if new[k]["top16"] and not old[k]["top16"]],
        lost=[k for k in old if old[k]["top16"] and not new[k]["top16"]],
        mean_candidates={"old_L0":sum(x["candidates"] for x in old.values())/64,
                         "A0":sum(x["candidates"] for x in new.values())/64},
        errors={name:[k for k,x in result.items() if x["error"]]
                for name,result in (("old_L0",old),("A0",new))}))


if __name__ == "__main__":
    main()
