"""v0.7.5: choose from already scored VAL200 results and existing timing records.

This module never calls the pose judge or evaluates a development dataset.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .common import WORK, val200_indices

ART = WORK / "artifacts/075"
CONFIGS = WORK / "configs"
BASELINE_QUALITY = WORK / "artifacts/071/quality_per_frame.csv"
BASELINE_TIMING = WORK / "artifacts/071/paired20_3runs.csv"
TIMING_IDS = WORK / "artifacts/071/timing20.json"
PHASE073 = WORK / "artifacts/073"
PHASE074 = WORK / "artifacts/074"


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                  allow_nan=False), encoding="utf-8")
    pending.replace(path)


def read_json(path: Path) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return result


def status(state: str, **fields) -> None:
    write_json(ART / "STATUS.json", dict(
        phase="075", status=state, pid=os.getpid(),
        updated_utc=datetime.now(timezone.utc).isoformat(), **fields))


def _source_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else WORK / path


def _flag(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value in (1, "1", "True", "true"):
        return True
    if value in (0, "0", "False", "false"):
        return False
    raise ValueError(f"Invalid Boolean result: {value!r}")


def _rows(path: Path) -> list[dict]:
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        if not files:
            raise ValueError(f"Empty result directory: {path}")
        return [read_json(p) for p in files]
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    raise ValueError(f"Expected CSV, JSONL or per-frame JSON directory: {path}")


def _frame_lists() -> tuple[list[int], dict[int, str], list[int]]:
    index_file = read_json(WORK / "artifacts/071/val200_indices.json")
    ids = val200_indices()
    keys = index_file.get("frame_keys")
    if len(ids) != 200 or not isinstance(keys, list) or len(keys) != 200:
        raise RuntimeError("Frozen VAL200 list is incomplete")
    key_by_id = dict(zip(ids, keys))
    if len(set(key_by_id.values())) != 200:
        raise RuntimeError("VAL200 frame keys are not unique")
    timing = read_json(TIMING_IDS)
    timing_ids = [int(i) for i in timing["indices"]]
    if len(timing_ids) != 20 or len(set(timing_ids)) != 20 or not set(timing_ids) <= set(ids):
        raise RuntimeError("Timing20 is not a 20-frame subset of VAL200")
    if timing.get("frame_keys") != [key_by_id[i] for i in timing_ids]:
        raise RuntimeError("Timing20 frame keys differ from VAL200")
    return ids, key_by_id, timing_ids


def quality_evidence(path: Path, variant: str, expected_ids: list[int],
                     keys: dict[int, str]) -> dict:
    """Read the existing 200 scored rows; never invoke the offline judge."""
    source = _source_path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    found: dict[int, dict] = {}
    for row in _rows(source):
        if row.get("variant", variant) != variant:
            continue
        if row.get("dataset", "val200") != "val200":
            raise ValueError(f"Wrong quality dataset in {source}")
        index = int(row["frame_index"])
        if index not in keys:
            raise ValueError(f"Quality row outside VAL200: {index}")
        if index in found or row["frame_key"] != keys[index]:
            raise ValueError(f"Duplicate or misaligned quality row: {index}")
        found[index] = row
    if set(found) != set(expected_ids):
        raise RuntimeError(f"Incomplete VAL200 for {variant}: {len(found)}/200")
    top16 = {keys[i]: _flag(found[i]["top16"]) for i in expected_ids}
    return dict(frames=200, top16=sum(top16.values()), top16_by_key=top16,
                quality_source=str(source.resolve()))


def timing_evidence(path: Path, variant: str, timing_ids: list[int],
                    keys: dict[int, str]) -> dict:
    """Read one existing paired three-round run on the same fixed 20 frames."""
    source = _source_path(path)
    if not source.is_file() or source.suffix != ".csv":
        raise ValueError(f"Expected existing timing CSV: {source}")
    data = _rows(source)
    variants = (variant,) if variant == "R_full" else (variant, "R_full")
    records: dict[tuple[str, int, int], float] = {}
    for row in data:
        name = row["variant"]
        if name not in variants:
            continue
        run, index = int(row["run"]), int(row["frame_index"])
        if run not in (1, 2, 3) or index not in timing_ids:
            raise ValueError(f"Timing row outside fixed run/frame set: {source}")
        if row["frame_key"] != keys[index]:
            raise ValueError(f"Timing frame key mismatch: {index}")
        value = float(row["total_ms"])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid timing value: {value}")
        key = name, run, index
        if key in records:
            raise ValueError(f"Duplicate timing row: {key}")
        records[key] = value
    expected = {(name, run, i) for name in variants
                for run in (1, 2, 3) for i in timing_ids}
    if set(records) != expected:
        raise RuntimeError(f"Incomplete paired timing for {variant}: "
                           f"{len(records)}/{len(expected)}")
    p95 = {name: [float(np.percentile(
        [records[name, run, i] for i in timing_ids], 95))
        for run in (1, 2, 3)] for name in variants}
    if variant == "R_full":
        ratio = 1.0
    else:
        ratio = float(np.median([
            records[variant, run, i] / records["R_full", run, i]
            for run in (1, 2, 3) for i in timing_ids]))
    return dict(p95_ms_by_round=p95[variant],
                baseline_p95_ms_by_round=p95["R_full"],
                paired_median_ratio=ratio,
                timing_source=str(source.resolve()))


def _stage_ready() -> None:
    previous = read_json(PHASE073 / "STATUS.json")
    training = read_json(PHASE074 / "STATUS.json")
    if previous.get("status") not in ("complete", "skipped"):
        raise RuntimeError("Phase 073 has not finished")
    if training.get("status") not in ("complete", "skipped"):
        raise RuntimeError("Phase 074 has not finished or been skipped")


def _manifest_paths(explicit: list[Path] | None) -> list[Path]:
    if explicit:
        return [_source_path(p) for p in explicit]
    paths = [PHASE073 / "validation_candidates.json"]
    trained = PHASE074 / "validation_candidates.json"
    if trained.is_file():
        paths.append(trained)
    return paths


def _candidate(item: dict, ids: list[int], keys: dict[int, str],
               timing_ids: list[int], manifest: Path) -> dict:
    name = str(item["name"])
    quality = quality_evidence(_source_path(item["quality_source"]),
                               str(item.get("quality_variant", name)), ids, keys)
    timing = timing_evidence(_source_path(item["timing_source"]),
                             str(item.get("timing_variant", name)), timing_ids, keys)
    if int(item.get("frames", 200)) != 200:
        raise ValueError(f"Invalid candidate frame count: {name}")
    if "top16" in item and int(item["top16"]) != quality["top16"]:
        raise ValueError(f"Candidate score disagrees with existing rows: {name}")
    if "p95_ms_by_round" in item and not np.allclose(
            item["p95_ms_by_round"], timing["p95_ms_by_round"], rtol=0, atol=1e-4):
        raise ValueError(f"Candidate timing disagrees with existing CSV: {name}")
    speed = (timing["paired_median_ratio"] <= .9 and all(
        a <= b for a, b in zip(timing["p95_ms_by_round"],
                               timing["baseline_p95_ms_by_round"])))
    pipeline = item["pipeline"]
    if not isinstance(pipeline, dict):
        raise ValueError(f"Pipeline specification missing: {name}")
    return dict(name=name, pipeline=pipeline, dataset="val200", frames=200,
                top16=quality["top16"], quality_pass=quality["top16"] >= 151,
                clearly_faster=speed, eligible=quality["top16"] >= 151 and speed,
                p95_ms_by_round=timing["p95_ms_by_round"],
                baseline_p95_ms_by_round=timing["baseline_p95_ms_by_round"],
                selection_p95_ms=float(np.median(timing["p95_ms_by_round"])),
                paired_median_ratio=timing["paired_median_ratio"],
                quality_source=quality["quality_source"],
                timing_source=timing["timing_source"],
                source_manifest=str(manifest.resolve()),
                top16_by_key=quality["top16_by_key"],
                coordinate_source=item.get("coordinate_source"))


def _no_model(row: dict) -> bool:
    pipeline = row["pipeline"]
    if pipeline.get("kind") == "reference066":
        return True
    if pipeline.get("kind") == "budget":
        return str(pipeline.get("name", "")).startswith("R")
    return bool(pipeline.get("no_model", False))


def pipeline_from_spec(spec: dict):
    """Resolve a frozen configuration only when a targeted coordinate check needs it."""
    kind = spec.get("kind")
    if kind == "budget":
        from .phase073_run import ALL_BUDGETS, configured_pipeline
        name = spec["name"]
        if name not in ALL_BUDGETS:
            raise ValueError(f"Unknown budget: {name}")
        pipe = configured_pipeline(ALL_BUDGETS[name])
        checkpoint = spec.get("checkpoint")
        if checkpoint is not None:
            if not ALL_BUDGETS[name].model:
                raise ValueError("A model checkpoint requires an M budget")
            import torch
            state = torch.load(_source_path(checkpoint), map_location="cpu",
                               weights_only=False)
            pipe.model.load_state_dict(state["model"])
            pipe.model.eval()
        return pipe
    if kind == "reference066":
        from .common import make_pipeline
        return make_pipeline("R_full")
    if kind == "factory":
        module_name, function_name = spec["entry"].rsplit(":", 1)
        if not module_name.startswith("pose_v07.phase074"):
            raise ValueError("Factory is limited to phase 074")
        factory = getattr(importlib.import_module(module_name), function_name)
        return factory(spec)
    raise ValueError(f"Unsupported pipeline kind: {kind!r}")


def choose(manifests: list[Path] | None = None) -> dict:
    """Freeze one pipeline after phases 073 and 074 finish; no quality inference."""
    _stage_ready()
    selected_path = CONFIGS / "selected_config.json"
    if selected_path.exists():
        raise RuntimeError(f"Selection already frozen: {selected_path}")
    ids, keys, timing_ids = _frame_lists()
    baseline_quality = quality_evidence(BASELINE_QUALITY, "R_full", ids, keys)
    baseline_timing = timing_evidence(BASELINE_TIMING, "R_full", timing_ids, keys)
    candidates = []
    names = set()
    for path in _manifest_paths(manifests):
        manifest = read_json(path)
        if manifest.get("dataset") != "val200" or manifest.get("frames") != 200:
            raise ValueError(f"Expected VAL200 candidate manifest: {path}")
        for item in manifest.get("candidates", []):
            row = _candidate(item, ids, keys, timing_ids, path)
            if row["name"] in names:
                raise ValueError(f"Repeated candidate name: {row['name']}")
            names.add(row["name"])
            candidates.append(row)
    eligible = [row for row in candidates if row["eligible"]]
    eligible.sort(key=lambda row: (row["selection_p95_ms"], -row["top16"],
                                   not _no_model(row), row["name"]))
    chosen = eligible[0] if eligible else None
    timestamp = datetime.now(timezone.utc).isoformat()
    frozen = dict(phase="075", name=chosen["name"] if chosen else "R_full",
                  pipeline=chosen["pipeline"] if chosen else {"kind": "reference066"},
                  dataset="val200", frames=200,
                  selected_from=chosen["source_manifest"] if chosen else
                                "no_eligible_candidate",
                  frozen_utc=timestamp)
    if chosen:
        frozen["validation_top16"] = chosen["top16"]
        frozen["validation_p95_ms_by_round"] = chosen["p95_ms_by_round"]
    # Check referenced implementation and weights before creating selection files.
    if chosen:
        pipeline_from_spec(frozen["pipeline"])
    frozen_dir = ART / "frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    for source in (Path(__file__), WORK / "pose_v07/phase073_budget.py",
                   WORK / "pose_v07/phase073_run.py"):
        if source.is_file():
            shutil.copy2(source, frozen_dir / source.name)
    checkpoint = frozen["pipeline"].get("checkpoint")
    if checkpoint:
        source = _source_path(checkpoint)
        if not source.is_file():
            raise FileNotFoundError(source)
        dest = frozen_dir / ("selected_" + source.name)
        shutil.copy2(source, dest)
        frozen["pipeline"]["checkpoint"] = str(dest)
    CONFIGS.mkdir(parents=True, exist_ok=True)
    with selected_path.open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, ensure_ascii=False, indent=2, allow_nan=False)
    comparison = dict(dataset="val200", frames=200,
                      baseline=dict(name="R_full", top16=baseline_quality["top16"],
                                    quality_source=baseline_quality["quality_source"],
                                    timing_source=baseline_timing["timing_source"],
                                    p95_ms_by_round=baseline_timing["p95_ms_by_round"]),
                      candidates=candidates)
    decision = dict(dataset="val200", frames=200,
                    selected=frozen["name"], selected_new=bool(chosen),
                    reason="lowest p95 among quality-passing faster candidates"
                    if chosen else "no candidate met 151/200 and clear speed gain",
                    frozen_utc=timestamp,
                    source_manifests=[str(p.resolve()) for p in _manifest_paths(manifests)])
    write_json(ART / "comparison.json", comparison)
    write_json(ART / "selection.json", decision)
    write_json(ART / "selected_config.json", frozen)
    write_json(ART / "config.json", frozen)
    status("prepared", selected=frozen["name"], next_step="summary")
    return frozen


def summary() -> dict:
    selected = read_json(CONFIGS / "selected_config.json")
    comparison = read_json(ART / "comparison.json")
    decision = read_json(ART / "selection.json")
    row = next((r for r in comparison["candidates"]
                if r["name"] == selected["name"]), None)
    if row is None:
        top16 = comparison["baseline"]["top16"]
        p95 = comparison["baseline"]["p95_ms_by_round"]
        ratio = 1.0
        sources = comparison["baseline"]
        quality_pass = top16 >= 151
        faster = False
    else:
        top16 = row["top16"]
        p95 = row["p95_ms_by_round"]
        ratio = row["paired_median_ratio"]
        sources = row
        quality_pass = row["quality_pass"]
        faster = row["clearly_faster"]
    coordinate_source = row.get("coordinate_source") if row else None
    if coordinate_source is None and (
            row is None or row["pipeline"].get("kind") in ("budget", "reference066")):
        # Changing only the fixed refinement iteration count leaves the
        # canonical input and coordinate adaptation implementation untouched.
        coordinate_source = str(WORK.parent / "research_pose_v06_20260928" /
            ("artifacts/066/coordinate_summary.json" if row is None or
             _no_model(row) else
             "artifacts/067/eval/dev500_pass1/coordinate_summary.json"))
    coordinate_pass = None
    if coordinate_source:
        coord = read_json(_source_path(coordinate_source))
        if coord.get("passed") != coord.get("n") or coord.get("n") not in (9, 60):
            coordinate_pass = False
        else:
            coordinate_pass = True
    result = dict(dataset="val200", frames=200, selected=selected["name"],
                  top16=top16, quality_pass=quality_pass,
                  coordinate_pass=coordinate_pass,
                  clearly_faster=faster, paired_median_ratio=ratio,
                  p95_ms_by_round=p95, final_100ms=all(x < 100 for x in p95),
                  intermediate_180ms=all(x <= 180 for x in p95),
                  quality_source=sources["quality_source"],
                  timing_source=sources["timing_source"],
                  coordinate_source=coordinate_source,
                  research_candidate=bool(decision["selected_new"]) and
                                     quality_pass and faster and
                                     coordinate_pass is True)
    write_json(ART / "acceptance_development.json", result)
    lines = ["# v0.7.5 固定200帧验收", "",
             f"已固定方案：{selected['name']}。",
             f"Top-16：{top16}/200；质量要求：至少151/200。",
             "三轮20帧完整在线推理p95：" +
             "、".join(f"{value:.2f} ms" for value in p95) + "。",
             f"坐标检查：{'通过' if coordinate_pass else '待补证据' if coordinate_pass is None else '失败'}。",
             "", "质量和时间均直接读取前阶段已有记录；本阶段没有重跑评分。"]
    (ART / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    state = "complete" if coordinate_pass is not None or not decision["selected_new"] else "needs_coordinates"
    status(state, selected=selected["name"], frames=200, next_step="phase076 report")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", nargs="?", choices=("choose", "summary", "all"),
                        default="all")
    parser.add_argument("--manifest", type=Path, action="append",
                        help="Use one or more already completed VAL200 candidate manifests")
    args = parser.parse_args(argv)
    ART.mkdir(parents=True, exist_ok=True)
    with (ART / "commands.txt").open("a", encoding="utf-8") as stream:
        stream.write(" ".join(sys.argv if argv is None else ["phase075", *argv]) + "\n")
    if args.step in ("choose", "all"):
        choose(args.manifest)
    if args.step in ("summary", "all"):
        summary()


if __name__ == "__main__":
    main()
