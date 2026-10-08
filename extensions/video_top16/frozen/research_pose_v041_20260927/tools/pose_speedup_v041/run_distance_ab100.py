"""Reproducible 100-frame A/B check on the fixed 5–20 side dataset."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .common import CONFIG, RUN, WORK, read, write
from .coverage import select_A, select_B, select_A_proj
from .refine import solve_starts
from tools.pose_speedup_v031.phase01_eval import judge


DATA = Path(os.environ.get(
    "POSE_AB100_DATA", str(WORK / "inputs" / "standard500_d5_20_57mm"),
))
LIBRARY = Path(os.environ.get('POSE_AB100_LIBRARY', str(RUN / "P2" / "M0_d5_40")))
OUTPUT = Path(os.environ.get(
    "POSE_AB100_OUTPUT",
    str(WORK / "artifacts" / "pose_speedup_v041" / "20260927_d5_20_ab100"),
))
SEED = 20260927
SAMPLE_COUNT = 100


def jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sample_indices() -> list[int]:
    return sorted(int(x) for x in np.random.default_rng(SEED).choice(
        500, SAMPLE_COUNT, replace=False,
    ))


def one(task):
    mode, index, observation, truth = task
    path = OUTPUT / mode / f"{index:04d}.json"
    if path.exists():
        result = read(path)
        assert result["frame_index"] == index and result["frame_key"] == observation["frame_key"]
        return result
    started = time.perf_counter()
    if mode == "A":
        starts, selection = select_A(observation, truth, LIBRARY)
    elif mode == 'A_proj':
        starts, selection = select_A_proj(observation, truth, LIBRARY)
    else:
        starts, selection = select_B(observation, LIBRARY)
    prediction = solve_starts(observation, starts, read(CONFIG))
    pose_ms = (time.perf_counter() - started) * 1000
    row = dict(
        frame_index=index, frame_key=observation["frame_key"],
        variant=mode, prediction=prediction, error=None,
    )
    judgment = judge((row, truth))
    result = dict(
        **row, selection=selection, judgment=judgment,
        starts=[s.tolist() for s in starts],
        pose_ms_parallel_diagnostic=pose_ms,
    )
    write(path, result)
    return result


def run_mode(mode: str, indices: list[int], obs: list[dict], gt: list[dict], workers: int):
    directory = OUTPUT / mode
    directory.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    tasks = [(mode, i, obs[i], gt[i]) for i in indices]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for completed, result in enumerate(pool.map(one, tasks), 1):
            assert result["frame_index"] == indices[completed - 1]
            if completed % 10 == 0:
                print(f"{mode}: {completed}/{len(indices)}", flush=True)
    print(f"{mode} completed in {time.perf_counter() - start:.1f}s", flush=True)


def summarize(indices: list[int], gt: list[dict], lineage: list[dict]):
    a = {i: read(OUTPUT / "A" / f"{i:04d}.json") for i in indices}
    b = {i: read(OUTPUT / "B" / f"{i:04d}.json") for i in indices}

    def stats(records, selected):
        rows = [records[i] for i in selected]
        values = [r["pose_ms_parallel_diagnostic"] for r in rows]
        return dict(
            frames=len(rows),
            top1=sum(bool(r["judgment"]["top1"]) for r in rows),
            top16=sum(bool(r["judgment"]["top16"]) for r in rows),
            empty=sum(not r["prediction"]["candidates"] for r in rows),
            pose_ms_parallel_diagnostic={
                "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)),
            } if rows else None,
            failed_indices=[i for i in selected if not records[i]["judgment"]["top16"]],
        )

    def has_error(i, error_type):
        return any(
            lineage[i]["kinds"][kind][field]
            for kind in ("center", "vertex")
            for field in (["missing_indices"] if error_type == "missing" else ["extras"])
        )

    distance = {
        i: float(np.linalg.norm(gt[i]["scene"]["tvec_gt"]) / 3)
        for i in indices
    }
    groups = {
        "5-10": [i for i in indices if distance[i] < 10],
        "10-20": [i for i in indices if distance[i] >= 10],
        "no_missing_or_extra": [i for i in indices if not has_error(i, "missing") and not has_error(i, "extra")],
        "at_least_one_missing": [i for i in indices if has_error(i, "missing")],
        "at_least_one_extra": [i for i in indices if has_error(i, "extra")],
    }
    paired = dict(
        both=sum(a[i]["judgment"]["top16"] and b[i]["judgment"]["top16"] for i in indices),
        A_only=sum(a[i]["judgment"]["top16"] and not b[i]["judgment"]["top16"] for i in indices),
        B_only=sum(b[i]["judgment"]["top16"] and not a[i]["judgment"]["top16"] for i in indices),
        neither=sum(not a[i]["judgment"]["top16"] and not b[i]["judgment"]["top16"] for i in indices),
    )
    report = dict(
        dataset=str(DATA), seed=SEED, sample_indices=indices,
        A=stats(a, indices), B=stats(b, indices), paired=paired,
        groups={name: {"A": stats(a, group), "B": stats(b, group)} for name, group in groups.items()},
        note="A uses hidden GT only for start selection; B selects using observation only. Both use identical refinement and offline judge. Timing was measured with parallel workers and is not serial latency.",
    )
    write(OUTPUT / "summary.json", report)
    print(json.dumps({
        "A_top16": report["A"]["top16"],
        "B_top16": report["B"]["top16"],
        "paired": paired,
        "groups": {k: {m: v[m]["top16"] for m in ("A", "B")} for k, v in report["groups"].items()},
    }, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", choices=("A", "A_proj", "B", "both", "all"), default="both")
    args = parser.parse_args()
    assert args.workers >= 1
    assert read(LIBRARY / "manifest.json")["complete"]
    obs = jsonl(DATA / "observations.jsonl")
    gt = jsonl(DATA / "hidden_gt.jsonl")
    lineage = jsonl(DATA / "error_lineage.jsonl")
    assert len(obs) == len(gt) == len(lineage) == 500
    assert all(obs[i]["frame_key"] == gt[i]["frame_key"] == lineage[i]["frame_key"] for i in range(500))
    assert select_B.__code__.co_varnames[:2] == ("observation", "library")
    indices = sample_indices()
    manifest = dict(
        dataset=str(DATA), count=SAMPLE_COUNT, seed=SEED,
        indices=indices, library=str(LIBRARY),
        config=str(CONFIG), workers=args.workers,
        configuration=read(CONFIG),
        distance_domain=[5, 20],
    )
    manifest_path = OUTPUT / "sample.json"
    if manifest_path.exists():
        assert read(manifest_path) == manifest, "Sampling contract changed"
    else:
        write(manifest_path, manifest)
    if args.mode in ("A", "both", "all"):
        run_mode("A", indices, obs, gt, args.workers)
    if args.mode in ("B", "both", "all"):
        run_mode("B", indices, obs, gt, args.workers)
    if args.mode in ('A_proj', 'all'):
        run_mode('A_proj', indices, obs, gt, args.workers)
    if all((OUTPUT / "A" / f"{i:04d}.json").exists() for i in indices) and all(
        (OUTPUT / "B" / f"{i:04d}.json").exists() for i in indices
    ):
        summarize(indices, gt, lineage)


if __name__ == "__main__":
    main()
