"""Scheduled v0.5.4 comparison. Run only in the agreed CPU window."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

GODSEYE = Path("D:/Projects/other/GodsEye")
for path in (GODSEYE / "research_pose_v05_20260927",
             GODSEYE / "research_pose_v0421_20260927",
             GODSEYE / "research_pose_v042_20260927",
             GODSEYE / "research_pose_v041_20260927",
             GODSEYE / "handoff_20260910/rubiks-cube-perception"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from tools.pose_speedup_v05.baseline import (BASE, CONFIG, DATA, LIBRARY,
                                             TIMING_IDS, fixed_100,
                                             prepare_legacy_config)
prepare_legacy_config()
from modules.v054.lazy_assignment import select_B_lazy, select_B_lazy_vectorized

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=("20", "100", "500"), required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--version", choices=("1", "2"), default="2")
    parser.add_argument("--audit-bounds", action="store_true")
    parser.add_argument("--compare-reference-time", action="store_true")
    args = parser.parse_args()
    if args.set == "20":
        ids = tuple(TIMING_IDS)
    elif args.set == "100":
        ids = fixed_100()
    else:
        ids = tuple(range(500))
    if args.limit:
        if args.limit < 1 or args.limit > len(ids):
            parser.error("--limit must be within the selected set")
        ids = ids[:args.limit]
    output = HERE / "runs" / ("v" + args.version + "_set" + args.set +
                             (f"_first{args.limit}" if args.limit else "") +
                             ("_audit" if args.audit_bounds else ""))
    output.mkdir(parents=True, exist_ok=True)
    observations = [json.loads(line) for line in
                    (DATA / "observations.jsonl").read_text(encoding="utf-8").splitlines()
                    if line.strip()]
    if len(observations) != 500:
        raise RuntimeError("Expected the frozen 500-frame observation set")
    reference = None
    if args.compare_reference_time:
        from tools.pose_speedup_v041.coverage import select_B
        reference = select_B
    comparison = output / "selection_equivalence.csv"
    assignment = output / "assignment_counts.csv"
    lower = output / "lower_bound_checks.csv"
    with comparison.open("w", newline="", encoding="utf-8") as fc, \
         assignment.open("w", newline="", encoding="utf-8") as fa:
        wc = csv.writer(fc)
        wa = csv.writer(fa)
        wc.writerow(("frame_index", "frame_key_equal", "same_template_ids",
                     "same_start_states", "max_start_abs_diff", "reference_count",
                     "new_count", "reference_ids", "new_ids"))
        wa.writerow(("frame_index", "pool", "valid_candidates", "bounds",
                     "full_matches", "matches_saved", "similarity_skips",
                     "bound_ms", "queue_ms", "new_total_ms", "reference_total_ms"))
        if args.audit_bounds:
            lower_stream = lower.open("w", newline="", encoding="utf-8")
            wl = csv.writer(lower_stream)
            wl.writerow(("frame_index", "template_id", "lower_bound",
                         "exact_score", "support"))
        else:
            lower_stream = None
            wl = None
        try:
            for ordinal, index in enumerate(ids, 1):
                observation = observations[index]
                frozen = json.loads((BASE / "pose/B" / f"{index:04d}.json")
                                    .read_text(encoding="utf-8"))
                stats = {}
                bound_audit = [] if args.audit_bounds else None
                tic = time.perf_counter()
                selector = select_B_lazy_vectorized if args.version == "2" else select_B_lazy
                starts, info = selector(observation, LIBRARY,
                                        config_path=CONFIG,
                                        statistics=stats,
                                        audit_bounds=bound_audit)
                new_ms = (time.perf_counter() - tic) * 1000
                reference_ms = ""
                if reference is not None:
                    tic = time.perf_counter()
                    reference_starts, reference_info = reference(observation, LIBRARY)
                    reference_ms = (time.perf_counter() - tic) * 1000
                    if reference_info.get("template_ids") != frozen["selection"].get("template_ids"):
                        raise AssertionError(f"Frame {index}: live R0 differs from frozen ids")
                    if len(reference_starts) != len(frozen["starts"]):
                        raise AssertionError(f"Frame {index}: live R0 start count differs")
                old_ids = frozen["selection"].get("template_ids", [])
                old_starts = np.asarray(frozen["starts"], dtype=float).reshape(-1, 8)
                new_starts = np.asarray(starts, dtype=float).reshape(-1, 8)
                same_shape = old_starts.shape == new_starts.shape
                max_diff = (float(np.max(np.abs(old_starts - new_starts)))
                            if same_shape and old_starts.size else (0.0 if same_shape else float("inf")))
                same_ids = old_ids == info.get("template_ids")
                same_states = same_shape and max_diff == 0.0
                same_key = frozen["frame_key"] == observation.get("frame_key")
                wc.writerow((index, same_key, same_ids, same_states,
                             max_diff, len(old_ids), len(starts),
                             json.dumps(old_ids), json.dumps(info.get("template_ids"))))
                wa.writerow((index, stats.get("pool"), stats.get("pool", 0) - stats.get("invalid", 0),
                             stats.get("lower_bounds"), stats.get("exact_assignments"),
                             stats.get("lower_bounds", 0) - stats.get("exact_assignments", 0),
                             stats.get("similarity_skips"), stats.get("bound_ms"),
                             stats.get("queue_ms"), new_ms, reference_ms))
                if wl is not None:
                    wl.writerows((index, template_id, bound, exact, support)
                                 for template_id, bound, exact, support in bound_audit)
                    lower_stream.flush()
                fc.flush()
                fa.flush()
                if not (same_ids and same_states and same_key):
                    raise AssertionError(f"Frame {index}: selected candidates differ from R0")
                if ordinal % 10 == 0 or ordinal == len(ids):
                    print(f"v0.5.4 {ordinal}/{len(ids)} verified; latest frame {index}", flush=True)
        finally:
            if lower_stream is not None:
                lower_stream.close()
    print(json.dumps(dict(frames=len(ids), equivalent=True, set=args.set,
                          audit_bounds=args.audit_bounds), ensure_ascii=False))


if __name__ == "__main__":
    main()
