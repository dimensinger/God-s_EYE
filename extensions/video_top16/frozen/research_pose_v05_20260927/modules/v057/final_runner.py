"""Integrated v0.5.7 quality and warm CPU timing runner.

Inputs and all fixed resources are preloaded. The timed method receives only
an observation. GT is passed to the unchanged judge after the method returns.
Timing excludes JSON/CSV I/O and offline judging, but includes the selected
input contract, selection, adjustment and final legal-output construction.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

from tools.pose_speedup_v05.baseline import (BASE, CONFIG, DATA, Context,
                                            TIMING_IDS, canonical_reference_input,
                                            fixed_100, prepare_legacy_config,
                                            read_json, read_jsonl)
from tools.pose_speedup_v05.lookup_v053 import ReverseLookupIndex
from .composition import SelectionOptions, select_composed

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "artifacts/v0.5.7"
R1_CHECKS = HERE.parents[1] / "artifacts/v0.5.1/run001"
OPTIONS = SelectionOptions(lookup=True, geometry_cache=True, lazy_assignment=True)


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _settings(config_path: Path):
    setup = read_json(config_path)
    if setup["input_contract"] not in ("R0", "R1") or setup["frames"] != 500:
        raise ValueError("Unknown input contract or frame count")
    if setup["online_uses_gt"] or setup["max_candidates"] != 16:
        raise ValueError("Unexpected online input or candidate limit")
    if setup["threads"] != 1:
        raise ValueError("This benchmark fixes one CPU thread")
    if os.getenv("OPENBLAS_NUM_THREADS") != "1" or os.getenv("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 before Python starts")
    import cv2
    cv2.setNumThreads(1)
    prepare_legacy_config()
    from modules.v056.batch_pose import solve_starts_batch
    return setup, solve_starts_batch


class Pipeline:
    def __init__(self, config_path: Path):
        self.setup, self.adjust = _settings(config_path)
        if self.setup["input_contract"] == "R1":
            coordinates = R1_CHECKS / "r1_coordinate60_summary.json"
            quality = R1_CHECKS / "r1_quality500_summary.json"
            if not coordinates.exists() or read_json(coordinates) != {"n": 60, "passed": 60}:
                raise RuntimeError("R1 coordinate 60/60 result is required")
            if not quality.exists() or read_json(quality).get("n") != 500:
                raise RuntimeError("R1 paired 500-frame quality result is required")
        self.context = Context()
        self.pose_cfg = read_json(CONFIG)
        self.batch_cfg = read_json(Path(self.setup["batch_settings"]))
        built = time.perf_counter()
        self.index = ReverseLookupIndex(self.context.library)
        self.index_build_ms = (time.perf_counter() - built) * 1000
        self.observations = read_jsonl(DATA / "observations.jsonl")
        if len(self.observations) != 500:
            raise ValueError("Expected 500 frozen observations")

    def infer(self, observation: dict):
        started = time.perf_counter()
        current = (canonical_reference_input(observation)
                   if self.setup["input_contract"] == "R1" else observation)
        converted = time.perf_counter()
        select_stats = {}
        starts, selection = select_composed(current, self.context, OPTIONS,
                                            index=self.index, statistics=select_stats)
        selected = time.perf_counter()
        prediction = self.adjust(current, starts, self.pose_cfg,
                                 batch_settings=self.batch_cfg)
        finished = time.perf_counter()
        return prediction, selection, dict(
            total_ms=(finished-started)*1000,
            input_ms=(converted-started)*1000,
            select_ms=(selected-converted)*1000,
            adjust_ms=(finished-selected)*1000,
            selection=select_stats,
        )


def _existing_structure():
    selection = read_json(OUT / "selection_run001/full500/0017.json")
    old = read_json(BASE / "pose/B/0017.json")
    batch = read_json(HERE.parent / "v056/full500_v2_rows/0017.json")
    assert selection["ids_equal"] and selection["starts_equal"]
    assert selection["template_ids"] == old["selection"]["template_ids"]
    assert batch["frame_index"] == 17 and batch["frame_key"] == old["frame_key"]
    assert isinstance(batch["prediction"]["candidates"], list)
    assert len(batch["prediction"]["candidates"]) <= 16
    assert isinstance(batch["judgment"]["top16"], bool)
    print(json.dumps(dict(frame=17, selection_templates=len(selection["template_ids"]),
                          output_candidates=len(batch["prediction"]["candidates"]),
                          top16=batch["judgment"]["top16"])))


def _quality(pipeline: Pipeline, mode: str, output: Path):
    from tools.pose_speedup_v041.full500 import judge_until_hit
    truths = read_jsonl(DATA / "hidden_gt.jsonl")
    if len(truths) != 500:
        raise ValueError("Expected 500 frozen truths for offline judgment")
    ids = fixed_100() if mode == "fixed100" else tuple(range(500))
    rows_dir = output / mode / "rows"
    for count, i in enumerate(ids, 1):
        path = rows_dir / f"{i:04d}.json"
        if path.exists():
            row = read_json(path)
            if row.get("frame_index") != i or row.get("input_contract") != pipeline.setup["input_contract"]:
                raise ValueError(f"Stale result at {path}")
        else:
            prediction, selection, times = pipeline.infer(pipeline.observations[i])
            judgment = judge_until_hit(prediction, truths[i])
            row = dict(frame_index=i, frame_key=pipeline.observations[i]["frame_key"],
                       input_contract=pipeline.setup["input_contract"],
                       selection=selection, prediction=prediction,
                       judgment=judgment, diagnostic_times=times)
            _write(path, row)
        if count % 10 == 0 or count == len(ids):
            print(f"{mode}: {count}/{len(ids)}; frame {i}", flush=True)
    rows = [read_json(rows_dir / f"{i:04d}.json") for i in ids]
    hits = sum(row["judgment"]["top16"] for row in rows)
    summary = dict(mode=mode, n=len(rows), top16=hits,
                   input_contract=pipeline.setup["input_contract"],
                   index_build_ms=pipeline.index_build_ms)
    _write(output / f"{mode}_summary.json", summary)
    if mode == "quality500":
        results = output / "results500.jsonl"
        temp = results.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(results)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def _guard_run(output: Path, pipeline: Pipeline):
    expected = dict(setup=pipeline.setup, pose_cfg=pipeline.pose_cfg,
                    batch_cfg=pipeline.batch_cfg,
                    library=str(pipeline.context.library),
                    observations=str(DATA / "observations.jsonl"))
    manifest = output / "run_manifest.json"
    if manifest.exists():
        if read_json(manifest) != expected:
            raise RuntimeError(f"Run configuration changed; use a new output directory: {output}")
    else:
        _write(manifest, expected)


def _timing(pipeline: Pipeline, output: Path):
    quality = output / "quality500_summary.json"
    if not quality.exists() or read_json(quality)["n"] != 500:
        raise RuntimeError("Run integrated 500-frame quality first")
    if read_json(quality)["top16"] < 376:
        raise RuntimeError("Quality is below the project threshold")
    for i in TIMING_IDS:
        pipeline.infer(pipeline.observations[i])
    all_rows = []
    for run in (1, 2, 3):
        for i in range(500):
            prediction, selection, times = pipeline.infer(pipeline.observations[i])
            all_rows.append(dict(run=run, frame_index=i,
                                 total_ms=times["total_ms"],
                                 input_ms=times["input_ms"],
                                 select_ms=times["select_ms"],
                                 adjust_ms=times["adjust_ms"],
                                 candidates=len(prediction["candidates"])))
            if (i+1) % 50 == 0:
                print(f"warm timing: round {run}/3, frame {i+1}/500", flush=True)
        path = output / "latency500_3runs.csv"
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        temp.replace(path)
    _write(output / "timing_meta.json", dict(index_build_ms=pipeline.index_build_ms,
                                             online_frames_per_run=500, rounds=3,
                                             excluded=["disk I/O", "offline GT judge",
                                                       "index construction", "prewarming"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("structure", "probe17", "fixed100", "quality500", "timing500"))
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.mode == "structure":
        _existing_structure()
        return
    if args.config is None:
        parser.error("--config is required for a run")
    pipeline = Pipeline(args.config)
    output = OUT / f"final_{pipeline.setup['input_contract'].lower()}"
    _guard_run(output, pipeline)
    if args.mode == "probe17":
        prediction, selection, times = pipeline.infer(pipeline.observations[17])
        reference = read_json(BASE / "pose/B/0017.json")
        if selection["template_ids"] != reference["selection"]["template_ids"]:
            raise AssertionError("Frame 17 selection changed")
        if not isinstance(prediction["candidates"], list) or len(prediction["candidates"]) > 16:
            raise AssertionError("Invalid integrated prediction shape")
        for pose in prediction["candidates"]:
            if len(pose["rvec"]) != 3 or len(pose["tvec"]) != 3 or "theta1_deg" not in pose or "theta2_deg" not in pose:
                raise AssertionError("Invalid candidate fields")
        print(json.dumps(dict(frame=17, templates=len(selection["template_ids"]),
                              candidates=len(prediction["candidates"]),
                              status=prediction["status"], diagnostic_ms=times["total_ms"])))
        return
    if args.mode in ("fixed100", "quality500"):
        _quality(pipeline, args.mode, output)
    else:
        _timing(pipeline, output)


if __name__ == "__main__":
    main()
