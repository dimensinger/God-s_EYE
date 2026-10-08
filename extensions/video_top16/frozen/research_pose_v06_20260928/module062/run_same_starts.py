"""Paired R1 adjustment comparison on the frozen 20 starts from v0.6.1."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
for folder in (WORK, ROOT / "handoff_20260910/rubiks-cube-perception",
               ROOT / "research_pose_v041_20260927",
               ROOT / "research_pose_v05_20260927"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from pose_v06.reference import Reference
from pose_v06.native_solver import adjust
from tools.pose_speedup_v05.baseline import canonical_reference_input


def _pose_distance(a: dict, b: dict) -> float:
    lhs = np.r_[a["rvec"], a["tvec"], a["theta1_deg"], a["theta2_deg"]]
    rhs = np.r_[b["rvec"], b["tvec"], b["theta1_deg"], b["theta2_deg"]]
    return float(np.max(np.abs(lhs-rhs)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--jacobian", action="store_true",
                        help="Also use the separately checked compiled direct derivative")
    args = parser.parse_args()
    if args.count < 1 or args.count > 20 or args.rounds < 1:
        raise ValueError("Expected 1..20 frozen frames and at least one round")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2
    cv2.setNumThreads(1)
    resources = json.loads((WORK / "configs/reference.json").read_text(encoding="utf-8"))
    ref = Reference(resources["reference_final_config"])
    with np.load(WORK / "artifacts/061/starts_fixed20.npz", allow_pickle=False) as pack:
        frame_indices = np.array(pack["frame_indices"], dtype=int)
        counts = np.array(pack["counts"], dtype=int)
        frozen_starts = np.array(pack["states"], dtype=float).reshape(20, -1, 8)
    out = WORK / "artifacts/062"
    out.mkdir(parents=True, exist_ok=True)
    # Compile outside the measured frames.  Use one actual q from the frozen set.
    from module062.compiled_core import state
    first = canonical_reference_input(ref.observations[int(frame_indices[0])])
    state(frozen_starts[0, 0], np.asarray(first["K"], float), first["image_size"])
    if args.jacobian:
        # Warm this variant, including the derivative JIT, outside measurement.
        adjust(first, frozen_starts[0, :counts[0]], ref.pipeline.pose_cfg,
               batch_settings=ref.pipeline.batch_cfg, compile_jacobian=True)
    rows = []
    for repeat in range(args.rounds):
        order = range(args.count) if repeat % 2 == 0 else range(args.count-1, -1, -1)
        for k in order:
            frame = int(frame_indices[k])
            observation = canonical_reference_input(ref.observations[frame])
            starts = frozen_starts[k, :counts[k]]
            if (repeat + k) % 2 == 0:
                methods = ("reference", "compiled")
            else:
                methods = ("compiled", "reference")
            results = {}
            timings = {}
            for method in methods:
                start = time.perf_counter()
                if method == "reference":
                    results[method] = ref.adjust_same_starts(observation, starts)
                else:
                    results[method] = adjust(observation, starts,
                                             ref.pipeline.pose_cfg,
                                             batch_settings=ref.pipeline.batch_cfg,
                                             compile_jacobian=args.jacobian)
                timings[method] = (time.perf_counter()-start)*1000.
            old = results["reference"]
            new = results["compiled"]
            same_count = len(old["candidates"]) == len(new["candidates"])
            pose_delta = (max((_pose_distance(a, b) for a, b in zip(
                old["candidates"], new["candidates"])), default=0.)
                          if same_count else float("inf"))
            same_parent = (same_count and all(a.get("parent_index") == b.get("parent_index")
                                               for a, b in zip(old["candidates"], new["candidates"])))
            same_source = (same_count and all(a.get("source") == b.get("source")
                                               for a, b in zip(old["candidates"], new["candidates"])))
            row = dict(frame_index=frame, round=repeat+1,
                       reference_ms=timings["reference"], compiled_ms=timings["compiled"],
                       speedup=timings["reference"] / timings["compiled"],
                       same_status=old["status"] == new["status"],
                       same_count=same_count, same_parent=same_parent,
                       same_source=same_source, max_pose_delta=pose_delta,
                       same_candidate_ids=([v["candidate_id"] for v in old["candidates"]]
                                           == [v["candidate_id"] for v in new["candidates"]]))
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    suffix = "_jac" if args.jacobian else ""
    with (out / f"same_starts{suffix}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(n=len(rows), exact_ids=sum(x["same_candidate_ids"] for x in rows),
                   pose_within_1e6=sum(x["max_pose_delta"] <= 1e-6 for x in rows),
                   reference_p95_ms=float(np.quantile([x["reference_ms"] for x in rows], .95)),
                   compiled_p95_ms=float(np.quantile([x["compiled_ms"] for x in rows], .95)))
    (out / f"same_starts_summary{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
