"""Quality, coordinate and CPU timing checks for the v0.6.6 composition."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from tools.pose_speedup_v05.baseline import COORD_IDS, TIMING_IDS, fixed_100, read_jsonl
from tools.pose_speedup_v041.full500 import judge_until_hit

from .composition_066 import Options, Pipeline

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "artifacts/066"
REFERENCE = json.loads((WORK / "configs/reference.json").read_text(encoding="utf-8"))
OBS = read_jsonl(Path(REFERENCE["dataset"]) / "observations.jsonl")
TRUTH = read_jsonl(Path(REFERENCE["dataset"]) / "hidden_gt.jsonl")


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")
    temp.replace(path)


def make_pipeline(config: Path):
    setup = json.loads(config.read_text(encoding="utf-8"))
    options = Options(**setup["options"])
    pipe = Pipeline(REFERENCE["reference_final_config"], options)
    return setup, pipe


def _check_manifest(folder: Path, setup: dict):
    manifest = folder / "manifest.json"
    expected = {"setup": setup, "reference": REFERENCE["reference_final_config"],
                "dataset": REFERENCE["dataset"], "library": REFERENCE["library"]}
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != expected:
        raise ValueError(f"Existing stage uses another configuration: {folder}")
    if not manifest.exists():
        save_json(manifest, expected)


def quality(config: Path, mode: str):
    setup, pipe = make_pipeline(config)
    stage = setup["name"]
    folder = OUT / "stages" / stage
    _check_manifest(folder, setup)
    ids = fixed_100() if mode == "fixed100" else tuple(range(500))
    rows = []
    for number, i in enumerate(ids, 1):
        file = folder / "rows" / f"{i:04d}.json"
        if file.exists():
            row = json.loads(file.read_text(encoding="utf-8"))
            if row["frame_key"] != OBS[i]["frame_key"]:
                raise ValueError(f"Stale row: {file}")
        else:
            prediction, selection, times = pipe.infer(OBS[i])
            judgment = judge_until_hit(prediction, TRUTH[i])
            row = {"frame_index": i, "frame_key": OBS[i]["frame_key"],
                   "selection": selection, "prediction": prediction,
                   "judgment": judgment, "diagnostic_times": times}
            save_json(file, row)
        rows.append(row)
        if number % 25 == 0:
            print(f"{stage} {mode}: {number}/{len(ids)}", flush=True)
    summary = {"stage": stage, "n": len(rows),
               "top1": sum(bool(r["judgment"]["top1"]) for r in rows),
               "top16": sum(bool(r["judgment"]["top16"]) for r in rows),
               "empty": sum(not r["prediction"]["candidates"] for r in rows),
               "candidate_shortfall": sum(len(r["prediction"]["candidates"]) < 16 for r in rows),
               "index_build_ms": pipe.index_build_ms}
    save_json(folder / f"{mode}_summary.json", summary)
    if mode == "quality500":
        path = folder / "results500.jsonl"
        temp = path.with_suffix(".jsonl.tmp")
        with temp.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(path)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def coordinates(config: Path):
    from tools.pose_speedup_v05.baseline import canonical_reference_input
    from tools.pose_speedup_v05.check_canonical_input import coordinates as point_coordinates
    from tools.pose_speedup_v042.reference import adapt, affine, transformed
    from tools.pose_speedup_v041.refine import input_points

    setup, pipe = make_pipeline(config)
    transforms = (("half", affine(.5, .5), [640, 360]),
                  ("double", affine(2, 2), [2560, 1440]),
                  ("crop_pad", affine(1, 1, -100, 30), [1180, 750]))
    rows = []
    for frame in COORD_IDS:
        source = OBS[frame]
        native_pred, native_sel, _ = pipe.infer(source)
        native_in = canonical_reference_input(source)
        native_data, native_state = input_points(native_in)
        for name, matrix, size in transforms:
            changed = adapt(transformed(source, matrix, size), matrix)
            changed_in = canonical_reference_input(changed)
            changed_data, changed_state = input_points(changed_in)
            pred, sel, _ = pipe.infer(changed)
            error = float(np.max(np.abs(point_coordinates(native_in) -
                                        point_coordinates(changed_in)), initial=0))
            same = native_state == changed_state and all(
                np.array_equal(native_data[k], changed_data[k])
                for k in ("xy", "kind", "weight", "K", "roi")) and native_data["image"] == changed_data["image"]
            n, m = native_pred["candidates"], pred["candidates"]
            values = lambda a: a["rvec"] + a["tvec"] + [a["theta1_deg"], a["theta2_deg"]]
            differences = [max(abs(float(x)-float(y)) for x, y in zip(values(a), values(b)))
                           for a, b in zip(n, m)]
            difference = max(differences, default=0.) if len(n) == len(m) else float("inf")
            passed = (same and error <= 1e-8 and
                      native_sel["template_ids"] == sel["template_ids"] and
                      len(n) == len(m) and difference <= 1e-6)
            rows.append({"frame": frame, "transform": name, "input_error_px": error,
                         "same_consumed": same,
                         "template_ids_equal": native_sel["template_ids"] == sel["template_ids"],
                         "candidate_count_equal": len(n) == len(m),
                         "max_parameter_difference": difference, "pass": passed})
        print(f"coordinates: {len(rows)}/60", flush=True)
    path = OUT / "coordinate_checks.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {"n": len(rows), "passed": sum(row["pass"] for row in rows)}
    save_json(OUT / "coordinate_summary.json", summary)
    print(json.dumps(summary), flush=True)


def timing(config: Path, mode: str, compare_config: Path | None = None):
    if os.getenv("OPENBLAS_NUM_THREADS") != "1" or os.getenv("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 before Python starts")
    import cv2
    cv2.setNumThreads(1)
    setup, pipe = make_pipeline(config)
    folder = OUT / "stages" / setup["name"]
    summary = folder / "quality500_summary.json"
    if mode == "timing500" and (not summary.exists() or
                                 json.loads(summary.read_text(encoding="utf-8"))["n"] != 500):
        raise RuntimeError("Run complete quality500 first")
    reference = None
    if mode == "paired20":
        if compare_config is None:
            from modules.v057.final_runner import Pipeline as ReferencePipeline
            reference = ReferencePipeline(Path(REFERENCE["reference_final_config"]))
        else:
            _, reference = make_pipeline(compare_config)
    for i in TIMING_IDS:
        pipe.infer(OBS[i])
        if reference is not None:
            reference.infer(OBS[i])
    ids = tuple(TIMING_IDS) if mode == "paired20" else tuple(range(500))
    rows = []
    for run in (1, 2, 3):
        for i in ids:
            order = ("old", "new") if (run + i) % 2 else ("new", "old")
            for variant in order if reference is not None else ("new",):
                active = reference if variant == "old" else pipe
                prediction, _, times = active.infer(OBS[i])
                rows.append({"run": run, "frame_index": i,
                             "variant": variant, **{k: times[k] for k in
                                ("input_ms", "select_ms", "adjust_ms", "total_ms")},
                             "candidates": len(prediction["candidates"])})
            if mode == "timing500" and (i + 1) % 50 == 0:
                print(f"timing500: run {run}, {i+1}/500", flush=True)
        suffix = ("paired20_" + setup["name"] + "_vs_" +
                  (json.loads(compare_config.read_text(encoding="utf-8"))["name"]
                   if compare_config else "v05"))
        path = OUT / ("latency500_3runs.csv" if mode == "timing500" else
                      suffix + ".csv")
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    save_json(OUT / "timing_meta.json", {"mode": mode, "index_build_ms": pipe.index_build_ms,
              "excluded": ["file I/O", "offline GT judge", "index build", "warmup"],
              "runs": 3, "frames_per_run": len(ids)})
    if mode == "paired20":
        paired = {}
        for row in rows:
            paired.setdefault((row["run"], row["frame_index"]), {})[row["variant"]] = row
        ratios = [value["new"]["total_ms"] / value["old"]["total_ms"]
                  for value in paired.values()]
        rounds = []
        for run in (1, 2, 3):
            subset = [value for (round_id, _), value in paired.items() if round_id == run]
            rounds.append({"run": run, "old_p95_ms": float(np.percentile(
                [v["old"]["total_ms"] for v in subset], 95)),
                "new_p95_ms": float(np.percentile(
                [v["new"]["total_ms"] for v in subset], 95))})
        result = {"new_stage": setup["name"],
                  "old_stage": (json.loads(compare_config.read_text(encoding="utf-8"))["name"]
                                if compare_config else "v05"),
                  "pairs": len(ratios), "median_new_old_ratio": float(np.median(ratios)),
                  "new_faster_pairs": sum(r < 1 for r in ratios), "rounds": rounds,
                  "default_adopt_speed": float(np.median(ratios)) <= .9 and all(
                      r["new_p95_ms"] <= r["old_p95_ms"] for r in rounds)}
        save_json(OUT / (suffix + "_summary.json"), result)
        print(json.dumps(result, ensure_ascii=False), flush=True)


def summarize(config: Path):
    setup = json.loads(config.read_text(encoding="utf-8"))
    folder = OUT / "stages" / setup["name"]
    actual = read_jsonl(folder / "results500.jsonl")
    original = read_jsonl(Path(REFERENCE["reference_results"]))
    lineage = read_jsonl(Path(REFERENCE["dataset"]) / "error_lineage.jsonl")
    if (len(actual) != len(original) or len(actual) != len(lineage) or
            any(a["frame_key"] != b["frame_key"] or
                a["frame_key"] != c["frame_key"]
                for a, b, c in zip(actual, original, lineage))):
        raise RuntimeError("Comparison frame keys differ")
    now = [bool(r["judgment"]["top16"]) for r in actual]
    old = [bool(r["judgment"]["top16"]) for r in original]
    gains = [i for i in range(500) if now[i] and not old[i]]
    losses = [i for i in range(500) if old[i] and not now[i]]
    groups = {"bbox_lt220": [], "bbox_220_399": [], "bbox_ge400": [],
              "at_most_3_observed": [], "missing": [], "extra": []}
    for i in range(500):
        short = min(TRUTH[i]["scene"]["cube_bbox"][2:])
        groups["bbox_lt220" if short < 220 else
               "bbox_220_399" if short < 400 else "bbox_ge400"].append(i)
        found = sum(len(points) for roi in OBS[i].get("observed_rois", [])
                    for points in roi.get("points", {}).values())
        if found <= 3:
            groups["at_most_3_observed"].append(i)
        kinds = lineage[i]["kinds"]
        if any(kinds[k]["missing_indices"] for k in ("center", "vertex")):
            groups["missing"].append(i)
        if any(kinds[k]["extras"] for k in ("center", "vertex")):
            groups["extra"].append(i)
    group_report = {name: {"n": len(ids), "top16": sum(now[i] for i in ids),
                           "reference_top16": sum(old[i] for i in ids)}
                    for name, ids in groups.items()}
    result = {"stage": setup["name"], "n": 500, "top1": sum(
              bool(r["judgment"]["top1"]) for r in actual),
              "top16": sum(now), "reference_top16": sum(old),
              "retained": sum(a and b for a, b in zip(now, old)),
              "gained": gains, "lost": losses,
              "empty": sum(not r["prediction"]["candidates"] for r in actual),
              "fewer_than_16": sum(len(r["prediction"]["candidates"]) < 16 for r in actual),
              "groups": group_report}
    save_json(OUT / "comparison.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def compare_stages():
    stages = ("v062", "v063", "v064a", "v065")
    ids = fixed_100()
    reference = {r["frame_index"]: r for r in
                 read_jsonl(Path(REFERENCE["reference_results"]))}
    previous = {i: bool(reference[i]["judgment"]["top16"]) for i in ids}
    summary = []
    for name in stages:
        folder = OUT / "stages" / name / "rows"
        current = {}
        for i in ids:
            row = json.loads((folder / f"{i:04d}.json").read_text(encoding="utf-8"))
            if row["frame_key"] != OBS[i]["frame_key"]:
                raise RuntimeError(f"Stage {name}: frame {i} key mismatch")
            current[i] = bool(row["judgment"]["top16"])
        gained = [i for i in ids if current[i] and not previous[i]]
        lost = [i for i in ids if previous[i] and not current[i]]
        summary.append({"stage": name, "n": len(ids), "top16": sum(current.values()),
                        "gained_from_previous": gained, "lost_from_previous": lost})
        previous = current
    save_json(OUT / "incremental100.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def memory(config: Path):
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
                "PrivateUsage")]
    def values():
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        get_current = ctypes.windll.kernel32.GetCurrentProcess
        get_current.restype = ctypes.c_void_p
        handle = get_current()
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        if not get_memory(
                handle, ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return {name: getattr(counters, name) / (1024 * 1024) for name in
                ("PeakWorkingSetSize", "WorkingSetSize", "PrivateUsage")}
    before = values()
    start = perf_counter()
    _, pipe = make_pipeline(config)
    after_build = values()
    built_ms = (perf_counter() - start) * 1000.0
    start = perf_counter()
    pipe.infer(OBS[17])
    first_infer_ms = (perf_counter() - start) * 1000.0
    after_first = values()
    result = {"before_mb": before, "after_index_mb": after_build,
              "after_first_infer_mb": after_first,
              "setup_ms_including_index": built_ms,
              "index_build_ms": pipe.index_build_ms,
              "first_infer_ms_including_compile_cache_load": first_infer_ms,
              "note": "Windows process working set, including loaded Python/runtime modules"}
    save_json(OUT / "memory_and_startup.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def decision(config: Path):
    comparison = json.loads((OUT / "comparison.json").read_text(encoding="utf-8"))
    coordinates = json.loads((OUT / "coordinate_summary.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((OUT / "latency500_3runs.csv").open(encoding="utf-8")))
    rounds = []
    for run in (1, 2, 3):
        subset = [r for r in rows if int(r["run"]) == run]
        if len(subset) != 500:
            raise RuntimeError(f"Timing run {run} has {len(subset)} frames")
        rounds.append({"run": run, **{
            key + "_" + statistic: float(value)
            for key in ("total_ms", "input_ms", "select_ms", "adjust_ms")
            for statistic, value in (
                ("p50", np.percentile([float(row[key]) for row in subset], 50)),
                ("p95", np.percentile([float(row[key]) for row in subset], 95)),
                ("max", max(float(row[key]) for row in subset)))}})
    speed = all(r["total_ms_p95"] < 100. for r in rounds)
    selection_alone_exceeds_budget = any(r["select_ms_p95"] >= 100. for r in rounds)
    quality = comparison["top16"]
    coordinate_ok = coordinates == {"n": 60, "passed": 60}
    adjust_dominates = all(r["adjust_ms_p95"] > r["select_ms_p95"] and
                           r["adjust_ms_p95"] > 55. for r in rounds)
    allow_067 = not speed and quality >= 407 and coordinate_ok and adjust_dominates
    reason = ("达到速度与质量目标，跳过067" if speed and quality >= 412 and coordinate_ok
              else "调整仍占主要耗时，允许067" if allow_067
              else "067条件不足；完成068并记录未达标原因")
    result = {"quality_top16": quality, "coordinate_passed": coordinate_ok,
              "rounds": rounds, "speed_passed": speed,
              "quality_current_preserved": quality >= 412,
              "quality_user_threshold": quality >= 376,
              "selection_alone_exceeds_100ms": selection_alone_exceeds_budget,
              "selection_lower_bound_note": (
                  "Some rounds have selection p95 >=100 ms; accelerating adjustment "
                  "alone cannot make whole-frame p95 <100 ms." if
                  selection_alone_exceeds_budget else "Selection p95 <100 ms in all rounds."),
              "allow_067": allow_067, "execute_067": allow_067,
              "reason": reason}
    save_json(OUT / "decision_067.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("probe", "probe20", "fixed100", "quality500", "coordinates", "paired20", "timing500", "summarize", "compare100", "memory", "decision"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--compare-config", type=Path)
    parser.add_argument("--frame", type=int, default=17)
    args = parser.parse_args()
    if len(OBS) != len(TRUTH) or len(OBS) != 500 or any(
            a["frame_key"] != b["frame_key"] for a, b in zip(OBS, TRUTH)):
        raise RuntimeError("Observation and GT frame keys differ")
    if args.mode == "compare100":
        compare_stages()
    elif args.mode == "memory":
        memory(args.config)
    elif args.mode in ("probe", "probe20"):
        from modules.v057.final_runner import Pipeline as ReferencePipeline
        from .run import _compare_prediction
        reference = ReferencePipeline(Path(REFERENCE["reference_final_config"]))
        _, pipe = make_pipeline(args.config)
        ids = TIMING_IDS if args.mode == "probe20" else (args.frame,)
        rows = []
        for i in ids:
            old_pred, old_select, _ = reference.infer(OBS[i])
            new_pred, new_select, _ = pipe.infer(OBS[i])
            selection_diff = _compare_prediction(old_select, new_select)
            prediction_diff = _compare_prediction(old_pred, new_pred)
            result = {"frame": i, "selection_diff": selection_diff[:10],
                      "prediction_diff": prediction_diff[:10],
                      "selection_diff_count": len(selection_diff),
                      "prediction_diff_count": len(prediction_diff),
                      "old_candidates": len(old_pred["candidates"]),
                      "new_candidates": len(new_pred["candidates"])}
            rows.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        if args.mode == "probe20":
            save_json(OUT / "baseline_probe20.json", rows)
        if any(r["selection_diff_count"] or r["prediction_diff_count"] for r in rows):
            raise AssertionError("Composition differs from reference")
    elif args.mode in ("fixed100", "quality500"):
        quality(args.config, args.mode)
    elif args.mode == "coordinates":
        coordinates(args.config)
    elif args.mode == "summarize":
        summarize(args.config)
    elif args.mode == "decision":
        decision(args.config)
    else:
        timing(args.config, args.mode, args.compare_config)


if __name__ == "__main__":
    main()
