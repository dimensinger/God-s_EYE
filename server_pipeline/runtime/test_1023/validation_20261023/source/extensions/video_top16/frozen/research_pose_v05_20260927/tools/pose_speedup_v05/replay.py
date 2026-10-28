"""Resumable R0/R1 pose replay for v0.5.1.

Use only during scheduled CPU evaluation.  Each frame has a separate file,
so an interrupted run resumes without repeating completed frames.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .baseline import (BASE, COORD_IDS, Context, DATA,
                       canonical_reference_input, fixed_100,
                       prepare_legacy_config, read_json, read_jsonl, refine, select)

OUT = Path(__file__).resolve().parents[2] / "artifacts/v0.5.1/run001"


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def vector(candidate):
    return np.asarray(candidate["rvec"] + candidate["tvec"] +
                      [candidate["theta1_deg"], candidate["theta2_deg"]])


def one(observation, context):
    start = time.perf_counter()
    starts, selection = select(observation, context)
    after_select = time.perf_counter()
    prediction = refine(observation, starts, context)
    finished = time.perf_counter()
    return dict(starts=[np.asarray(q).tolist() for q in starts], selection=selection,
                prediction=prediction, select_ms=(after_select-start)*1000,
                refine_ms=(finished-after_select)*1000)


def compare(row, reference):
    starts_equal = row["selection"]["template_ids"] == reference["selection"]["template_ids"]
    left, right = row["prediction"]["candidates"], reference["prediction"]["candidates"]
    same_count = len(left) == len(right)
    parameter_error = max((float(np.max(np.abs(vector(a)-vector(b)))) for a,b in zip(left,right)),default=0.0)
    return dict(template_ids_equal=starts_equal, candidates_count_equal=same_count,
                max_parameter_difference=parameter_error,
                output_within_1e_6=starts_equal and same_count and parameter_error<=1e-6,
                reference_top16=reference["judgment"]["top16"])


def run_independent(task):
    mode, i, base, truth = task
    from tools.pose_speedup_v041.full500 import judge_until_hit
    path = OUT / mode / f"{i:04d}.json"
    if path.exists():
        return i
    current = canonical_reference_input(base) if mode == "r1_quality500" else base
    row = one(current, Context())
    row["judgment"] = judge_until_hit(row["prediction"], truth)
    historical = read_json(BASE / "pose/B" / f"{i:04d}.json")
    row["comparison"] = compare(row, historical)
    row["comparison"]["judgment_equal"] = row["judgment"]["top16"] == historical["judgment"]["top16"]
    write(path,row)
    return i


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("r0_fixed100", "r1_coordinate60", "r1_quality500"))
    parser.add_argument("--limit", type=int, default=0, help="development only; 0 means full set")
    parser.add_argument("--workers", type=int, default=1, help="independent-frame workers; coordinate checks always serial")
    args = parser.parse_args()
    prepare_legacy_config()
    from tools.pose_speedup_v041.full500 import judge_until_hit
    from tools.pose_speedup_v042.reference import adapt, affine, transformed
    observations = read_jsonl(DATA / "observations.jsonl")
    truths = read_jsonl(DATA / "hidden_gt.jsonl")
    context = Context()
    if args.mode == "r0_fixed100":
        indices = fixed_100()
    elif args.mode == "r1_coordinate60":
        indices = COORD_IDS
    else:
        indices = range(500)
    if args.limit:
        indices = list(indices)[:args.limit]
    if args.workers > 1:
        if args.mode == "r1_coordinate60":
            raise ValueError("Coordinate checks must use the serial path")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_independent, (args.mode, i, observations[i], truths[i])) for i in indices]
            for n, future in enumerate(as_completed(futures), 1):
                i = future.result()
                if n % 10 == 0 or n == len(futures):
                    print(args.mode, n, len(futures), i, flush=True)
        indices = list(indices)
    else:
        indices = list(indices)
    for n, i in enumerate(indices if args.workers == 1 else (), 1):
        base = observations[i]
        historical = read_json(BASE / "pose/B" / f"{i:04d}.json")
        if args.mode == "r1_coordinate60":
            native = canonical_reference_input(base)
            native_path = OUT / "r1_coordinate60" / f"{i:04d}_native.json"
            if native_path.exists():
                native_row = read_json(native_path)
            else:
                native_row = one(native, context)
                native_row["judgment"] = judge_until_hit(native_row["prediction"], truths[i])
                write(native_path, native_row)
            for name, A, image in (("half", affine(.5,.5), [640,360]),
                                   ("double", affine(2,2), [2560,1440]),
                                   ("crop_pad", affine(1,1,-100,30), [1180,750])):
                path = OUT / "r1_coordinate60" / f"{i:04d}_{name}.json"
                if path.exists():
                    continue
                current = canonical_reference_input(adapt(transformed(base,A,image),A))
                row = one(current, context)
                row["judgment"] = judge_until_hit(row["prediction"], truths[i])
                row["comparison"] = compare(row, native_row | {"judgment":native_row["judgment"]})
                row["comparison"]["judgment_equal"] = row["judgment"]["top16"] == native_row["judgment"]["top16"]
                write(path, row)
                assert row["comparison"]["output_within_1e_6"] and row["comparison"]["judgment_equal"], (i,name)
        else:
            path = OUT / args.mode / f"{i:04d}.json"
            if path.exists():
                continue
            current = canonical_reference_input(base) if args.mode == "r1_quality500" else base
            row = one(current, context)
            row["judgment"] = judge_until_hit(row["prediction"], truths[i])
            row["comparison"] = compare(row, historical)
            row["comparison"]["judgment_equal"] = row["judgment"]["top16"] == historical["judgment"]["top16"]
            write(path,row)
        print(args.mode, n, len(indices), i, flush=True)
    if args.limit:
        return
    if args.mode == "r1_coordinate60":
        rows = [read_json(OUT / args.mode / f"{i:04d}_{name}.json") for i in indices for name in ("half","double","crop_pad")]
        summary = dict(n=len(rows),passed=sum(r["comparison"]["output_within_1e_6"] and r["comparison"]["judgment_equal"] for r in rows))
        assert summary == {"n":60,"passed":60}
    else:
        rows = [read_json(OUT / args.mode / f"{i:04d}.json") for i in indices]
        summary = dict(n=len(rows),top16=sum(r["judgment"]["top16"] for r in rows),
                       template_ids_equal=sum(r["comparison"]["template_ids_equal"] for r in rows),
                       output_within_1e_6=sum(r["comparison"]["output_within_1e_6"] for r in rows),
                       judgment_equal=sum(r["comparison"]["judgment_equal"] for r in rows),
                       lost=[int(i) for i,r in zip(indices,rows) if r["comparison"]["reference_top16"] and not r["judgment"]["top16"]],
                       gained=[int(i) for i,r in zip(indices,rows) if not r["comparison"]["reference_top16"] and r["judgment"]["top16"]])
        if args.mode == "r0_fixed100":
            assert summary["top16"] == 84
    write(OUT / f"{args.mode}_summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
