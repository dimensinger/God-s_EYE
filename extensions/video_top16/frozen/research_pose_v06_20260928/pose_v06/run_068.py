"""Independent v0.6.8 evaluation. No holdout data are touched by preflight.

The selected development configuration must be frozen in selected_config.json
before `generate` can create the independent set or `evaluate` can inspect it.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tools.pose_speedup_v05.baseline import TIMING_IDS, read_jsonl
from tools.pose_speedup_v041.full500 import judge_until_hit


WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
OUT = WORK / "artifacts" / "068"
INTENT = json.loads((WORK / "configs" / "holdout_generation_intent.json").read_text(encoding="utf-8"))
DATA = Path(INTENT["output_directory"])
FREEZE = WORK / "configs" / "selected_config.json"
REFERENCE = json.loads((WORK / "configs" / "reference.json").read_text(encoding="utf-8"))
BUILDER = ROOT / "research_pose_v041_20260927" / "tools" / "pose_speedup_v041" / "build_distance500.py"
PROCESS_STARTED_UTC = dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def progress(state: str, done: int, total: int, next_step: str) -> None:
    write_json(OUT / "STATUS.json", {"phase": "0.6.8", "state": state,
               "process_id": os.getpid(), "started_utc": PROCESS_STARTED_UTC,
               "completed_frames": done, "total_frames": total,
               "next_step": next_step})


def preflight() -> dict:
    from .dataset_067 import verify_disjoint
    split = verify_disjoint()
    assert INTENT["state"] == "registered_only_not_generated_or_scored"
    assert int(INTENT["geometry_seed_base"]) == 2800000000
    assert INTENT["count"] == 500
    assert not DATA.exists() or not any(DATA.iterdir()), "Holdout already exists; never overwrite it"
    assert BUILDER.is_file()
    assert not FREEZE.exists(), "Configuration already frozen; use status rather than preflight"
    result = {"status": "prepared_only", "split": split, "builder": str(BUILDER),
              "holdout_exists": DATA.exists(), "freeze_exists": FREEZE.exists()}
    write_json(OUT / "preflight.json", result)
    return result


def frozen() -> dict:
    if not FREEZE.is_file():
        raise RuntimeError("selected_config.json must be frozen before holdout use")
    result = json.loads(FREEZE.read_text(encoding="utf-8"))
    if result.get("frozen") is not True or result.get("development_result_final") is not True:
        raise RuntimeError("Final development decision not recorded")
    if result.get("selected_mode") not in {"v05", "v06"}:
        raise RuntimeError("Unknown selected mode")
    if not Path(result["stage_config"]).is_file():
        raise RuntimeError("Selected v0.6 configuration missing")
    snapshot = OUT / "frozen_selection_snapshot.json"
    if snapshot.is_file() and json.loads(snapshot.read_text(encoding="utf-8")) != result:
        raise RuntimeError("Frozen selection changed after independent-data generation")
    stage_snapshot = OUT / "frozen_stage_config_snapshot.json"
    if stage_snapshot.is_file():
        actual_stage = json.loads(Path(result["stage_config"]).read_text(encoding="utf-8"))
        if json.loads(stage_snapshot.read_text(encoding="utf-8")) != actual_stage:
            raise RuntimeError("Selected stage configuration changed after independent-data generation")
    return result


def generate() -> dict:
    choice = frozen()
    if DATA.exists() and any(DATA.iterdir()):
        raise FileExistsError(f"Refusing to overwrite holdout: {DATA}")
    from .dataset_067 import verify_disjoint
    split = verify_disjoint()
    cmd = [sys.executable, str(BUILDER), "--out", str(DATA),
           "--geometry-seed", "2800000000", "--error-seed", "2026092868",
           "--distance-seed", "2026092869", "--focal-px", "1920"]
    write_json(OUT / "generation_command.json", {"argv": cmd, "split": split,
               "frozen_choice": choice, "state": "launched"})
    write_json(OUT / "frozen_selection_snapshot.json", choice)
    write_json(OUT / "frozen_stage_config_snapshot.json",
               json.loads(Path(choice["stage_config"]).read_text(encoding="utf-8")))
    progress("generating_independent_data", 0, 500, "Check generator process and output directory")
    started = time.perf_counter()
    subprocess.run(cmd, check=True)
    prefix = "v068_holdout500:"
    for name in ("observations.jsonl", "hidden_gt.jsonl", "error_lineage.jsonl"):
        path = DATA / name
        records = read_jsonl(path)
        if len(records) != 500:
            raise RuntimeError(f"Generator wrote {len(records)} rows to {path}")
        for i, row in enumerate(records):
            row["frame_key"] = f"{prefix}{i:04d}"
        tmp = path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        tmp.replace(path)
    config_path = DATA / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["frame_key_prefix"] = prefix
    config["raw_geometry_seed_rule"] = "2800000000 + frame_index"
    write_json(config_path, config)
    result = {"argv": cmd, "split": split, "elapsed_s": time.perf_counter() - started,
              "frame_key_prefix": prefix, "state": "generated_not_scored"}
    write_json(OUT / "generation_command.json", result)
    progress("independent_data_generated", 500, 500, "Run selfcheck")
    return result


def read_holdout() -> tuple[list, list, list]:
    frozen()
    config = json.loads((DATA / "config.json").read_text(encoding="utf-8"))
    expected_config = {"count": 500, "geometry_seed": 2800000000,
                       "error_seed": 2026092868, "distance_seed": 2026092869,
                       "assumed_focal_px": 1920.0, "physical_cube_side_mm": 57.0,
                       "frame_key_prefix": "v068_holdout500:"}
    if any(config.get(key) != value for key, value in expected_config.items()):
        raise RuntimeError("Independent dataset config differs from pre-registration")
    data_snapshot = OUT / "holdout_data_config_snapshot.json"
    if data_snapshot.is_file() and json.loads(data_snapshot.read_text(encoding="utf-8")) != config:
        raise RuntimeError("Independent dataset config changed after first selfcheck")
    obs = read_jsonl(DATA / "observations.jsonl")
    gt = read_jsonl(DATA / "hidden_gt.jsonl")
    lineage = read_jsonl(DATA / "error_lineage.jsonl")
    if len(obs) != len(gt) or len(gt) != len(lineage) or len(gt) != 500:
        raise RuntimeError("Holdout must have 500 matched records")
    keys = [r["frame_key"] for r in obs]
    if len(set(keys)) != 500 or keys != [r["frame_key"] for r in gt] or keys != [r["frame_key"] for r in lineage]:
        raise RuntimeError("Holdout frame_key mismatch")
    if keys != [f"v068_holdout500:{i:04d}" for i in range(500)]:
        raise RuntimeError("Independent frame_keys must not collide with development-set keys")
    seeds = [int(r["scene"]["seed"]) for r in gt]
    if seeds != list(range(2800000000, 2800000500)):
        raise RuntimeError("Holdout geometry seeds differ from pre-registration")
    return obs, gt, lineage


def selfcheck() -> dict:
    obs, gt, lineage = read_holdout()
    data_snapshot = OUT / "holdout_data_config_snapshot.json"
    if not data_snapshot.is_file():
        write_json(data_snapshot, json.loads((DATA / "config.json").read_text(encoding="utf-8")))
    errors = []
    progress("checking_independent_data", 0, 500, "Continue GT direct judgment")
    for i, row in enumerate(gt):
        scene = row["scene"]
        candidate = {"rank": 1, "candidate_id": f"offline_gt_{i:04d}",
                     "rvec": scene["rvec_gt"], "tvec": scene["tvec_gt"],
                     "axis": scene["axis"], "theta1_deg": scene["theta1_deg"],
                     "theta2_deg": scene["theta2_deg"]}
        result = judge_until_hit({"candidates": [candidate]}, row)
        if not result["top16"]:
            errors.append({"frame": i, "key": row["frame_key"],
                           "judgment": result})
        if (i + 1) % 50 == 0:
            print(f"GT selfcheck {i + 1}/500", flush=True)
            progress("checking_independent_data", i + 1, 500, "Continue GT direct judgment")
    result = {"n": 500, "passed": 500 - len(errors), "errors": errors,
              "frame_keys_aligned": True, "seeds_aligned": True,
              "camera_focal_px": 1920, "cube_side_mm": 57}
    write_json(OUT / "holdout_selfcheck.json", result)
    if errors:
        raise AssertionError(f"GT direct judge failed {len(errors)} frames")
    progress("independent_gt_selfcheck_passed", 500, 500, "Run V5 and v0.6 scoring")
    return result


def pipelines():
    from modules.v057.final_runner import Pipeline as ReferencePipeline
    from .composition_066 import Pipeline as NewPipeline, Options
    choice = frozen()
    old = ReferencePipeline(Path(REFERENCE["reference_final_config"]))
    setup = json.loads(Path(choice["stage_config"]).read_text(encoding="utf-8"))
    new = NewPipeline(REFERENCE["reference_final_config"], Options(**setup["options"]))
    return old, new


def evaluate() -> dict:
    obs, gt, _ = read_holdout()
    checked = OUT / "holdout_selfcheck.json"
    if not checked.is_file() or json.loads(checked.read_text(encoding="utf-8"))["passed"] != 500:
        raise RuntimeError("Run holdout GT selfcheck before inference")
    old, new = pipelines()
    variants = {"v05": old, "v06": new}
    totals = {}
    progress("scoring_independent_data", 0, 1000, "Continue V5 and v0.6 scoring")
    for label, pipe in variants.items():
        if pipe is None:
            continue
        folder = OUT / "quality_rows" / label
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(500):
            path = folder / f"{i:04d}.json"
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
                if row["frame_key"] != obs[i]["frame_key"]:
                    raise RuntimeError(f"Stale score row: {path}")
            else:
                prediction, selection, times = pipe.infer(obs[i])
                if len(prediction["candidates"]) > 16:
                    raise RuntimeError("Too many candidates")
                judgment = judge_until_hit(prediction, gt[i])
                row = {"frame_index": i, "frame_key": obs[i]["frame_key"],
                       "prediction": prediction, "selection": selection,
                       "judgment": judgment, "diagnostic_times": times}
                write_json(path, row)
            rows.append(row)
            if (i + 1) % 25 == 0:
                print(f"{label}: {i + 1}/500", flush=True)
                progress("scoring_independent_data", (0 if label == "v05" else 500) + i + 1,
                         1000, "Continue V5 and v0.6 scoring")
        totals[label] = {"n": len(rows),
                         "top1": sum(bool(r["judgment"]["top1"]) for r in rows),
                         "top16": sum(bool(r["judgment"]["top16"]) for r in rows),
                         "empty": sum(len(r["prediction"]["candidates"]) == 0 for r in rows),
                         "shortfall": sum(len(r["prediction"]["candidates"]) < 16 for r in rows)}
        write_json(OUT / f"quality_{label}.json", totals[label])
    progress("independent_scoring_complete", 1000, 1000, "Summarize and run paired CPU time")
    return totals


def _wilson(successes: int, total: int) -> list[float]:
    if total == 0:
        return [float("nan"), float("nan")]
    z = 1.959963984540054
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [float(center - half), float(center + half)]


def summarize() -> dict:
    obs, gt, lineage = read_holdout()
    rows_by_variant = {}
    for label in ("v05", "v06"):
        paths = [OUT / "quality_rows" / label / f"{i:04d}.json" for i in range(500)]
        if not all(path.is_file() for path in paths):
            raise RuntimeError(f"{label} has incomplete holdout scoring")
        rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        if any(row["frame_key"] != obs[i]["frame_key"] for i, row in enumerate(rows)):
            raise RuntimeError(f"{label} frame_key mismatch")
        rows_by_variant[label] = rows
    old = np.asarray([bool(r["judgment"]["top16"]) for r in rows_by_variant["v05"]])
    new = np.asarray([bool(r["judgment"]["top16"]) for r in rows_by_variant["v06"]])
    rng = np.random.default_rng(2026092870)
    draws = rng.integers(0, 500, size=(10000, 500))
    differences = (new.astype(int) - old.astype(int))[draws].mean(axis=1)
    group_ids = {"bbox_lt220": [], "bbox_220_399": [], "bbox_ge400": [],
                 "at_most_3_observed": [], "missing": [], "extra": []}
    flat = []
    for i in range(500):
        bbox = gt[i]["scene"]["cube_bbox"]
        short = min(bbox[2], bbox[3])
        bin_name = "bbox_lt220" if short < 220 else "bbox_220_399" if short < 400 else "bbox_ge400"
        group_ids[bin_name].append(i)
        points = sum(len(points) for roi in obs[i].get("observed_rois", [])
                     for points in roi.get("points", {}).values())
        if points <= 3:
            group_ids["at_most_3_observed"].append(i)
        kinds = lineage[i]["kinds"]
        missing = any(kinds[k]["missing_indices"] for k in ("center", "vertex"))
        extra = any(kinds[k]["extras"] for k in ("center", "vertex"))
        if missing:
            group_ids["missing"].append(i)
        if extra:
            group_ids["extra"].append(i)
        flat.append({"frame_index": i, "frame_key": obs[i]["frame_key"],
                     "v05_top1": int(rows_by_variant["v05"][i]["judgment"]["top1"]),
                     "v05_top16": int(old[i]),
                     "v06_top1": int(rows_by_variant["v06"][i]["judgment"]["top1"]),
                     "v06_top16": int(new[i]),
                     "bbox_short_px": short, "bbox_area_px2": bbox[2] * bbox[3],
                     "observed_points": points, "missing": int(missing),
                     "extra": int(extra), "distance_sides": float(np.linalg.norm(
                         gt[i]["scene"]["tvec_gt"]) / 3)})
    with (OUT / "holdout_quality_per_frame.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader(); writer.writerows(flat)
    group_report = {name: {"n": len(ids), "v05": int(old[ids].sum()),
                           "v06": int(new[ids].sum())}
                    for name, ids in group_ids.items()}
    result = {"n": 500, "v05": {"top16": int(old.sum()),
              "top1": sum(bool(r["judgment"]["top1"]) for r in rows_by_variant["v05"]),
              "wilson95": _wilson(int(old.sum()), 500)},
              "v06": {"top16": int(new.sum()),
              "top1": sum(bool(r["judgment"]["top1"]) for r in rows_by_variant["v06"]),
              "wilson95": _wilson(int(new.sum()), 500)},
              "difference_fraction": float(new.mean() - old.mean()),
              "paired_bootstrap95": [float(np.percentile(differences, 2.5)),
                                     float(np.percentile(differences, 97.5))],
              "bootstrap_seed": 2026092870, "bootstrap_resamples": 10000,
              "gained": [int(i) for i in np.flatnonzero(new & ~old)],
              "lost": [int(i) for i in np.flatnonzero(old & ~new)],
              "retained": int((new & old).sum()), "groups": group_report,
              "source_rows": str(OUT / "quality_rows"),
              "source_csv": str(OUT / "holdout_quality_per_frame.csv")}
    write_json(OUT / "holdout_comparison.json", result)
    return result


def _windows_memory() -> tuple[int, int] | None:
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                        ("PrivateUsage", ctypes.c_size_t)]
        value = Counters()
        value.cb = ctypes.sizeof(value)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(value), value.cb)
        return (int(value.WorkingSetSize), int(value.PeakWorkingSetSize)) if ok else None
    except (AttributeError, OSError):
        return None


def _memory_rss_bytes() -> int | None:
    win = _windows_memory()
    if win is not None:
        return win[0]
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except ImportError:
        return None


def _memory_peak_bytes() -> int | None:
    win = _windows_memory()
    return win[1] if win is not None else None


def timing() -> dict:
    if os.getenv("OPENBLAS_NUM_THREADS") != "1" or os.getenv("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 before Python starts")
    import cv2
    cv2.setNumThreads(1)
    obs, _, _ = read_holdout()
    if not (OUT / "holdout_comparison.json").is_file():
        raise RuntimeError("Complete and summarize holdout quality before timing")
    before_build = _memory_rss_bytes()
    started = time.perf_counter()
    old, new = pipelines()
    built_ms = (time.perf_counter() - started) * 1000
    after_build = _memory_rss_bytes()
    warm_started = time.perf_counter()
    for i in TIMING_IDS:
        old.infer(obs[i])
        new.infer(obs[i])
    warmup_ms = (time.perf_counter() - warm_started) * 1000
    after_warmup = _memory_rss_bytes()
    peak_sampled_rss = max((x for x in (before_build, after_build, after_warmup) if x is not None), default=None)
    samples = []
    progress("timing_independent_data", 0, 500, "Continue same-process paired timing")
    for i in range(500):
        for label, pipe in (("v05", old), ("v06", new)) if i % 2 else (("v06", new), ("v05", old)):
            prediction, _, times = pipe.infer(obs[i])
            if len(prediction["candidates"]) > 16:
                raise RuntimeError("Too many candidates")
            samples.append({"frame_index": i, "variant": label,
                            **{key: times[key] for key in
                               ("input_ms", "select_ms", "adjust_ms", "total_ms")},
                            "candidates": len(prediction["candidates"])})
        if (i + 1) % 50 == 0:
            print(f"holdout timing: {i + 1}/500", flush=True)
            progress("timing_independent_data", i + 1, 500,
                     "Continue same-process paired timing")
            memory_now = _memory_rss_bytes()
            if memory_now is not None:
                peak_sampled_rss = max(peak_sampled_rss or 0, memory_now)
    with (OUT / "holdout_latency_paired.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader(); writer.writerows(samples)
    result = {"frames": 500, "paired": True, "alternating_order": True,
              "mode": "single_process_single_thread_preloaded_and_warm",
              "pipeline_build_ms_excluding_python_import": built_ms,
              "first_20_frame_per_variant_warmup_ms": warmup_ms,
              "rss_bytes_before_build": before_build,
              "rss_bytes_after_build": after_build,
              "rss_bytes_after_warmup": after_warmup,
              "rss_bytes_after_timing": _memory_rss_bytes(),
              "sampled_peak_rss_bytes": peak_sampled_rss,
              "os_reported_peak_rss_bytes": _memory_peak_bytes(),
              "memory_note": "Windows process PeakWorkingSetSize is the OS peak; also sampled RSS at stage boundaries and each 50 frames",
              "old_index_build_ms": getattr(old, "index_build_ms", None),
              "new_index_build_ms": new.index_build_ms,
              "python": sys.version, "platform": platform.platform(),
              "numpy": np.__version__, "opencv": cv2.__version__,
              "OPENBLAS_NUM_THREADS": os.getenv("OPENBLAS_NUM_THREADS"),
              "OMP_NUM_THREADS": os.getenv("OMP_NUM_THREADS"),
              "excluded": ["dataset file I/O", "offline GT judge", "pipeline build", "warmup"],
              "variants": {}}
    for label in ("v05", "v06"):
        selected = [row for row in samples if row["variant"] == label]
        result["variants"][label] = {key: {
            "p50": float(np.percentile([row[key] for row in selected], 50)),
            "p95": float(np.percentile([row[key] for row in selected], 95)),
            "max": float(max(row[key] for row in selected)),
            "slowest_frame": int(max(selected, key=lambda row: row[key])["frame_index"])}
            for key in ("input_ms", "select_ms", "adjust_ms", "total_ms")}
    write_json(OUT / "holdout_timing.json", result)
    progress("independent_timing_complete", 500, 500, "Render figures and final report")
    return result


def report() -> dict:
    choice = frozen()
    comparison = json.loads((OUT / "holdout_comparison.json").read_text(encoding="utf-8"))
    timing_data = json.loads((OUT / "holdout_timing.json").read_text(encoding="utf-8"))
    fig_manifest = OUT / "figures" / "manifest.json"
    if not fig_manifest.is_file():
        raise RuntimeError("Generate figures before final report")
    formal_path = Path(choice["development_timing_csv"])
    coordinate_path = Path(choice["coordinate_summary_path"])
    formal = list(csv.DictReader(formal_path.open(encoding="utf-8", newline="")))
    coordinates = json.loads(coordinate_path.read_text(encoding="utf-8"))
    formal_rounds = []
    for run in (1, 2, 3):
        subset = [row for row in formal if int(row["run"]) == run]
        values = [float(row["total_ms"]) for row in subset]
        if len(values) != 500:
            raise RuntimeError(f"Formal timing round {run} incomplete")
        formal_rounds.append({"run": run, "p50_ms": float(np.percentile(values, 50)),
                              "p95_ms": float(np.percentile(values, 95)),
                              "max_ms": float(max(values)),
                              "select_p95_ms": float(np.percentile([float(row["select_ms"]) for row in subset], 95)),
                              "adjust_p95_ms": float(np.percentile([float(row["adjust_ms"]) for row in subset], 95))})
    quality = int(choice["development_quality_top16"])
    speed_ok = all(row["p95_ms"] < 100 for row in formal_rounds)
    coordinate_ok = coordinates.get("n") == 60 and coordinates.get("passed") == 60
    acceptance = {"development_quality_top16": quality,
                  "original_quality_threshold_passed": quality >= 376,
                  "current_quality_412_preserved": quality >= 412,
                  "coordinates_60_passed": coordinate_ok,
                  "warm_cpu_p95_under_100ms_all_three": speed_ok,
                  "original_acceptance_passed": quality >= 376 and coordinate_ok and speed_ok,
                  "independent_500_complete": True,
                  "independent_v05_top16": comparison["v05"]["top16"],
                  "independent_v06_top16": comparison["v06"]["top16"],
                  "deployed": False,
                  "selected_mode": choice["selected_mode"]}
    write_json(OUT / "acceptance.json", acceptance)
    groups = comparison["groups"]
    optional_status_path = WORK / "artifacts" / "067" / "STATUS.json"
    optional_status = json.loads(optional_status_path.read_text(encoding="utf-8")) if optional_status_path.is_file() else {}
    group_lines = [f"| {name} | {val['n']} | {val['v05']} | {val['v06']} |"
                   for name, val in groups.items()]
    lines = [
        "# v0.6 最终研究报告",
        "",
        f"推荐配置：{choice['selected_mode']}。原因见 `{choice['selection_reason_path']}`。本阶段没有部署。",
        "",
        "## 主要结果",
        "",
        f"开发集500帧：Top-16 为 {quality}/500；Top-1 为 {choice['development_quality_top1']}/500。",
        f"最终组合自身坐标检查：{coordinates['passed']}/{coordinates['n']}。",
        "本笔记本单进程、单线程，开发集500帧三轮预热后全入口 p95："
        + ", ".join(f"{row['p95_ms']:.1f} ms" for row in formal_rounds) + "。",
        f"原始质量下限（376/500）{'达到' if acceptance['original_quality_threshold_passed'] else '未达到'}；"
        f"保持当前412/500质量{'达到' if acceptance['current_quality_412_preserved'] else '未达到'}；"
        f"100 ms三轮速度{'达到' if speed_ok else '未达到'}。",
        "",
        "## 各阶段实际贡献",
        "",
        "0.6.1固定了同一套输入与对照；在其带记录器的20帧分析中，调整器里可见性检查占约65.2%，完整表面检查约14.7%。带记录器的时间不作为正式速度。",
        "0.6.2编译投影、可见性和直接导数。同批起点的20帧三轮对照中，调整p95从2384 ms到751 ms；完整500保持412/500，但13帧候选排序因极小浮点平局改变。因此它是经完整质量复核的研究组件，整段优化循环仍未编译。",
        "0.6.3局部坐标与小块盒版本未采用：虽与原遮挡判断逐点一致，但整段速度慢于0.6.2。正深度充分条件下的快速表面检查单独进入组合。",
        "0.6.4取消重复的正负导数探测，仍在真实试探姿态重算匹配与可见性。与0.6.2同进程配对时逐帧中位时间比0.569，完整500保持412/500；额外的匹配费用下界方案速度无净收益，未采用。",
        "0.6.5合并索引命中点的编译查询，500帧的4096粗池与16起点完全相同；同进程20帧三轮配对时间的中位改善11.8%。本机选择阶段仍远超25 ms设计预算。",
        "0.6.6将采用组件放在独立可重入入口并自行完成开发集质量、坐标和三轮整帧时间；具体数值见其阶段报告与本报告上方。",
        f"0.6.7状态：{optional_status.get('state', '未记录')}。其是否执行、模型是否采用及原因见阶段报告。",
        "各阶段单独计时来自不同运行时刻，不能直接把毫秒差相加估计最终速度。",
        ("当前正式三轮里，调整阶段p95为" +
         ", ".join(f"{r['adjust_p95_ms']:.1f} ms" for r in formal_rounds) +
         "；选择阶段p95为" +
         ", ".join(f"{r['select_p95_ms']:.1f} ms" for r in formal_rounds) +
         "。若尚未达100 ms，先从同机最耗时的阶段继续优化，并同时处理任何已经单独超过100 ms的阶段。"),
        "",
        "## 新独立500帧",
        "",
        "数据使用新三维姿态、原真实误差迁移生成器、57 mm魔方、1920 px焦距、5–20边长距离。"
        " 原始三维几何种子2800000000–2800000499，和开发、训练、验证集均无交集。"
        " 500个观测、GT与误差记录逐帧对应，GT自身直接进入裁判500/500通过。",
        f"V5 R1：Top-16 {comparison['v05']['top16']}/500，Top-1 {comparison['v05']['top1']}/500，"
        f"Wilson 95%区间 {comparison['v05']['wilson95'][0]:.3f}–{comparison['v05']['wilson95'][1]:.3f}。",
        f"v0.6：Top-16 {comparison['v06']['top16']}/500，Top-1 {comparison['v06']['top1']}/500，"
        f"Wilson 95%区间 {comparison['v06']['wilson95'][0]:.3f}–{comparison['v06']['wilson95'][1]:.3f}。",
        f"同一帧比较：新增{len(comparison['gained'])}，失去{len(comparison['lost'])}，"
        f"配对差异{100*comparison['difference_fraction']:+.1f}个百分点；"
        f"按帧重采样95%区间{100*comparison['paired_bootstrap95'][0]:+.1f}至"
        f"{100*comparison['paired_bootstrap95'][1]:+.1f}个百分点。",
        "独立集同进程交替测得全入口p95："
        f"V5 {timing_data['variants']['v05']['total_ms']['p95']:.1f} ms，"
        f"v0.6 {timing_data['variants']['v06']['total_ms']['p95']:.1f} ms。"
        f" 新版最慢帧是{timing_data['variants']['v06']['total_ms']['slowest_frame']:04d}。",
        "",
        "| 分组 | 帧数 | V5通过 | v0.6通过 |",
        "|---|---:|---:|---:|",
        *group_lines,
        "",
        "## 加载与内存",
        "",
        f"独立集计时进程中，两条管线顺序建立合计{timing_data['pipeline_build_ms_excluding_python_import']:.1f} ms；"
        f"各自20帧第一次预热合计{timing_data['first_20_frame_per_variant_warmup_ms']:.1f} ms。"
        "这两个合计数不能拆分成单条管线的启动时间。",
        f"实际测到的新版索引建立时间{timing_data['new_index_build_ms']:.1f} ms；"
        f"两条管线一起加载后的进程常驻内存{timing_data['rss_bytes_after_build']}字节，"
        f"操作系统报告的进程峰值常驻内存{timing_data['os_reported_peak_rss_bytes']}字节。"
        "这包含两套管线与Python进程，不能把单个索引大小当整条管线内存。",
        f"运行环境：Python {timing_data['python'].split()[0]}，NumPy {timing_data['numpy']}，"
        f"OpenCV {timing_data['opencv']}，OpenBLAS与OpenMP均设单线程。",
        "",
        "## 范围与限制",
        "",
        "这里只检验匿名关键点与模拟真实误差的单帧几何求解。真实RGB端到端速度和真实逐面片GT质量尚未在本版验证。"
        "相机焦距1920 px为固定模拟假设，未用真实相机标定测得。"
        "各阶段拆分p95分别计算，不能相加当作整帧p95。"
        "全部逐帧预测、裁判、时间、图表数据与生成种子保存在本阶段目录。",
    ]
    (OUT / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "REPORT.md").write_text("# v0.6.8 已完成\n\n完整结论见 [FINAL_REPORT.md](FINAL_REPORT.md)。\n", encoding="utf-8")
    write_json(OUT / "STATUS.json", {"phase": "0.6.8", "state": "complete",
               "holdout_generated": True, "holdout_scored": True,
               "original_acceptance_passed": acceptance["original_acceptance_passed"],
               "next_step": "No automatic deployment; review the final report"})
    index = {}
    for n in range(61, 69):
        key = f"0{n}"
        folder = WORK / "artifacts" / key
        status_path = folder / "STATUS.json"
        status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
        index[key] = {"state": status.get("state", "unrecorded"),
                      "status": str(status_path) if status_path.is_file() else None,
                      "report": str(folder / "REPORT.md") if (folder / "REPORT.md").is_file() else None}
    write_json(OUT / "status_index.json", index)
    return acceptance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "generate", "selfcheck", "evaluate", "summarize", "timing", "plots", "report", "run_all"))
    args = parser.parse_args()
    if args.mode == "preflight": result = preflight()
    elif args.mode == "generate": result = generate()
    elif args.mode == "selfcheck": result = selfcheck()
    elif args.mode == "evaluate": result = evaluate()
    elif args.mode == "summarize": result = summarize()
    elif args.mode == "timing": result = timing()
    elif args.mode == "plots":
        from .plot_068 import plots
        result = plots()
    elif args.mode == "report": result = report()
    else:
        if not DATA.exists(): generate()
        if not (OUT / "holdout_selfcheck.json").exists(): selfcheck()
        evaluate()
        summarize()
        if not (OUT / "holdout_timing.json").exists(): timing()
        from .plot_068 import plots
        plots()
        result = report()
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
