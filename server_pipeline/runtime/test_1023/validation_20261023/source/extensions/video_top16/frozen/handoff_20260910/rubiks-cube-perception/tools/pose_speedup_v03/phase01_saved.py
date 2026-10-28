"""Offline diagnosis of saved refinement starts; never an online solver result."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .phase00 import LEGACY, OUT as PHASE00, ROOT, V2, lines, read, save as save_p0

RUN = ROOT / "artifacts/pose_speedup_v03/20260925_run001"
OUT = RUN / "phase01"
ARCHIVE = LEGACY / "artifacts/pose_speedup_v02/20260924_run001"
ARCHIVE_HISTORY = LEGACY / "artifacts/pose_mixed_joint_v1/20260923_run001"


def dump(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def candidate(q, rank):
    q = np.asarray(q, float)
    if q.shape != (8,) or not np.isfinite(q).all():
        return None
    return dict(rank=rank, candidate_id=hashlib.sha1(np.ascontiguousarray(q).view(np.uint8)).hexdigest()[:16],
                rvec=q[:3].tolist(), tvec=q[3:6].tolist(), axis="z",
                theta1_deg=float(np.degrees(q[6])), theta2_deg=float(np.degrees(q[7])))


def worker(task):
    row, truth, reference = task
    from tools.pose_mixed_joint.judge_cache import MemoJudge
    oracle = MemoJudge(truth)
    entries = row["refinement_results"]
    outcomes = []
    for index, item in enumerate(entries[:16]):
        c = candidate(item.get("end_state"), 1)
        if c is None:
            outcomes.append(dict(index=index, usable=False, hit=False, reason="NONFINITE_END"))
            continue
        try:
            verdict = oracle(dict(candidates=[c]))
            hit = verdict["top16_hit"]
            outcomes.append(dict(index=index, usable=True, hit=hit,
                                 support=item.get("support"), cost=item.get("cost")))
        except (ValueError, ArithmeticError, FloatingPointError) as exc:
            outcomes.append(dict(index=index, usable=False, hit=False, reason=type(exc).__name__))
    short = {str(n): any(x["hit"] for x in outcomes[:n]) for n in (4, 8, 16)}
    return dict(frame_key=row["frame_key"], starts=len(entries),
                shortlists=short, evaluated=outcomes,
                reference_hit=bool(reference["reference_judge"]["top16_hit"]),
                geometry_renders=oracle.renders,
                replay_only=True,
                limitation="Only saved optimized end states from existing starts; no new proposal or online runtime claim")


def main():
    if read(PHASE00 / "status.json")["state"] != "COMPLETE":
        raise RuntimeError("Phase 0 inventory has not passed")
    rows = list(lines(ARCHIVE / "groups_observe64/results.jsonl"))
    truths = {x["frame_key"]: x for x in lines(ARCHIVE_HISTORY / "p1/A11/hidden_gt.jsonl")}
    references = {x["frame_key"]: x for x in lines(ARCHIVE / "visibility_prepared/diag64/results.jsonl")}
    if len(rows) != 64 or any(x["frame_key"] not in truths or x["frame_key"] not in references for x in rows):
        raise RuntimeError("Saved start, truth, and reference keys differ")
    tasks = [(x, truths[x["frame_key"]], references[x["frame_key"]]) for x in rows]
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / "config.json", dict(source=str(ARCHIVE / "groups_observe64/results.jsonl"),
                                  labels=str(ARCHIVE_HISTORY / "p1/A11/hidden_gt.jsonl"),
                                  max_starts=16, workers=4, replay_only=True,
                                  no_online_speed_claim=True))
    done = {}
    path = OUT / "candidate_origins.jsonl"
    if path.exists():
        for item in lines(path):
            done[item["frame_key"]] = item
    started = time.perf_counter()
    pending = [task for task in tasks if task[0]["frame_key"] not in done]
    dump(OUT / "status.json", dict(state="RUNNING", completed=len(done), total=64))
    with path.open("a", encoding="utf-8") as stream, ProcessPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(worker, task): task[0]["frame_key"] for task in pending}
        for future in as_completed(futures):
            result = future.result()
            done[result["frame_key"]] = result
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            dump(OUT / "status.json", dict(state="RUNNING", completed=len(done), total=64,
                                           elapsed_s=time.perf_counter() - started))
    ordered = [done[x["frame_key"]] for x in rows]
    shortlist = {str(n): sum(x["shortlists"][str(n)] for x in ordered) for n in (4, 8, 16)}
    dump(OUT / "shortlist_review.json", dict(frames=64, shortlist_upper_hits=shortlist,
          reference_hits=sum(x["reference_hit"] for x in ordered),
          frames_with_no_saved_starts=sum(x["starts"] == 0 for x in ordered),
          replay_only=True,
          caveat="Optimized endpoints are used as an upper-bound diagnostic. Proposal generation, final selection, and elapsed time are not replayed."))
    categories = []
    for x in ordered:
        if x["reference_hit"]:
            kind = "REFERENCE_SUCCEEDED"
        elif not x["starts"]:
            kind = "NO_RECORDED_REFINEMENT_START"
        elif x["shortlists"]["16"]:
            kind = "SAVED_REFINEMENT_CAN_RECOVER_BUT_FINAL_REFERENCE_FAILED"
        else:
            kind = "NO_RECOVERY_IN_FIRST_16_SAVED_REFINEMENTS_OR_UNDETERMINED"
        categories.append(dict(frame_key=x["frame_key"], category=kind, replay_only=True))
    with (OUT / "failure_categories.jsonl").open("w", encoding="utf-8") as stream:
        for x in categories: stream.write(json.dumps(x) + "\n")
    # Existing full-call traces are used only to identify likely costs, not to add nested times.
    timing_path = ARCHIVE / "visibility_prepared/timing500/measurements.jsonl"
    timing = list(lines(timing_path))
    if len(timing) != 1000:
        raise RuntimeError("Expected two actual full-inference versions on 500 registered inputs")
    by_variant = collections.defaultdict(list)
    for x in timing:
        by_variant[x["variant"]].append(float(x["elapsed_ms"]))
    dump(OUT / "cost_probe.json", dict(source=str(timing_path), actual_full_calls=True,
         frames_per_variant={k: len(v) for k, v in by_variant.items()},
         median_ms={k: float(np.median(v)) for k, v in by_variant.items()},
         p95_ms={k: float(np.percentile(v, 95)) for k, v in by_variant.items()},
         stage_breakdown="Unavailable as mutually exclusive intervals; do not add nested stage timings"))
    (OUT / "DECISION.md").write_text(
        "# Saved-start diagnosis\n\n"
        f"Among 64 diagnostic frames, first 4/8/16 previously optimized starts contain "
        f"a passing pose on {shortlist['4']}/{shortlist['8']}/{shortlist['16']} frames. "
        "These are replay-only upper bounds. The source of the starts still used the full old search. "
        "Proceed to a separately budgeted geometry-only online prototype; do not claim these counts as its accuracy.\n",
        encoding="utf-8")
    dump(OUT / "status.json", dict(state="COMPLETE", completed=64, total=64,
                                   replay_only=True, shortlist_upper_hits=shortlist))


if __name__ == "__main__":
    main()
