"""Reproducible v0.6.1 inspection, paired replay and CPU profiling."""
from __future__ import annotations

import argparse
import contextlib
import csv
import importlib.metadata
import json
import os
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tools.pose_speedup_v05.baseline import (COORD_IDS, TIMING_IDS, fixed_100,
                                            read_jsonl)
from .reference import Reference

WORK = Path(__file__).resolve().parents[1]
OUT = WORK / "artifacts/061"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               allow_nan=False), encoding="utf-8")


def read_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return cfg


def indices(name):
    return {"fixed20": tuple(TIMING_IDS), "fixed100": fixed_100(),
            "dev500": tuple(range(500)), "holdout500": ()}[name]


def _root_config(cfg):
    return Path(cfg["reference_final_config"])


def _versions():
    names = ("numpy", "scipy", "opencv-python", "numba")
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def inspect(cfg):
    from tools.pose_speedup_v05.baseline import DATA, LIBRARY
    data = Path(cfg["dataset"])
    lib = Path(cfg["library"])
    ref_path = _root_config(cfg)
    if data.resolve() != DATA.resolve() or lib.resolve() != LIBRARY.resolve():
        raise ValueError("v0.6.1 paths differ from the frozen R1 baseline")
    if json.loads(ref_path.read_text(encoding="utf-8"))["input_contract"] != "R1":
        raise ValueError("Expected final R1 input contract")
    observations = read_jsonl(data / "observations.jsonl")
    truths = read_jsonl(data / "hidden_gt.jsonl")
    lineage = read_jsonl(data / "error_lineage.jsonl")
    keys = lambda rows: [r["frame_key"] for r in rows]
    ok = len(observations) == len(truths) == len(lineage) == 500 and keys(observations) == keys(truths) == keys(lineage)
    if not ok or len(set(keys(observations))) != 500:
        raise AssertionError("500 frame keys do not match observation, GT, lineage")
    shapes = {}
    for name in ("core.npy", "xy.npy", "mask.npy"):
        a = np.load(lib / name, mmap_mode="r")
        shapes[name] = {"shape": list(a.shape), "dtype": str(a.dtype),
                        "bytes": (lib / name).stat().st_size}
    if shapes["core.npy"]["shape"][0] != 294912:
        raise AssertionError("Template count changed")
    result = {"reference_final_config": str(ref_path.resolve()),
              "reference_results": str(Path(cfg["reference_results"]).resolve()),
              "files": {n: {"path": str((data / n).resolve()),
                            "bytes": (data / n).stat().st_size}
                        for n in ("observations.jsonl", "hidden_gt.jsonl", "error_lineage.jsonl")},
              "frames": 500, "frame_key_match": ok,
              "gt_top_level_fields": list(truths[0]),
              "gt_scene_fields": list(truths[0]["scene"]),
              "fixed20": list(TIMING_IDS), "fixed100": list(fixed_100()),
              "coordinate20": list(COORD_IDS), "library": str(lib.resolve()),
              "arrays": shapes, "python": platform.python_version(),
              "python_executable": os.sys.executable,
              "platform": platform.platform(), "cpu": platform.processor(),
              "versions": _versions(),
              "OPENBLAS_NUM_THREADS": os.getenv("OPENBLAS_NUM_THREADS"),
              "OMP_NUM_THREADS": os.getenv("OMP_NUM_THREADS"),
              "power_mode": "not measured; use constant AC power for formal timing",
              "compiler_path": "D:/mingW/bin/g++.exe",
              "numba_available": _versions()["numba"] is not None}
    write_json(WORK / "configs/resources.json", result)
    write_json(OUT / "reference_manifest.json", result)
    return result


def gt_selfcheck(cfg):
    """An offline dataset check. This is never called by an online inference path."""
    from tools.pose_speedup_v041.full500 import judge_until_hit
    truths = read_jsonl(Path(cfg["dataset"]) / "hidden_gt.jsonl")
    failures = []
    for i, truth in enumerate(truths):
        scene = truth["scene"]
        candidate = dict(rank=1, candidate_id=f"offline_gt_{i:04d}",
                         rvec=scene["rvec_gt"], tvec=scene["tvec_gt"],
                         axis=scene["axis"], theta1_deg=scene["theta1_deg"],
                         theta2_deg=scene["theta2_deg"])
        result = judge_until_hit({"candidates":[candidate]}, truth)
        if not result["top16"]:
            failures.append({"frame_index":i, "frame_key":truth["frame_key"],
                             "detail":result["candidate_judgments"]})
    out = {"n":len(truths), "passed":len(truths)-len(failures), "failures":failures,
           "source":"unchanged v0.4.1 continuous-area judge; GT pose supplied offline"}
    write_json(OUT / "gt_selfcheck.json", out)
    if failures:
        raise AssertionError(f"GT selfcheck failed on {len(failures)} frames")
    return out


def _compare_prediction(a, b, *, prefix=""):
    """Schema-aware comparison of original and replay, preserving strict numbers."""
    mismatches = []
    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y)):
                if key in ("timings", "work_counts", "stage_counts"):
                    continue
                if key not in x or key not in y:
                    mismatches.append((path + "." + key, "missing")); continue
                walk(x[key], y[key], path + "." + key)
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                mismatches.append((path, f"length {len(x)} vs {len(y)}")); return
            for i, (xx, yy) in enumerate(zip(x, y)):
                walk(xx, yy, path + f"[{i}]")
        elif isinstance(x, (int, float)) and not isinstance(x, bool) and isinstance(y, (int, float)) and not isinstance(y, bool):
            tol = 1e-9 if path.endswith("observation_cost") else 1e-6
            if not np.isfinite(x) or not np.isfinite(y) or abs(x-y) > tol:
                mismatches.append((path, f"{x} vs {y}"))
        elif x != y:
            mismatches.append((path, f"{x} vs {y}"))
    walk(a, b, prefix)
    return mismatches


def compare(cfg, name="fixed20"):
    from tools.pose_speedup_v041.geometry import project
    ref = Reference(_root_config(cfg))
    expected = {r["frame_index"]: r for r in read_jsonl(Path(cfg["reference_results"]))}
    rows = []
    states = []
    sizes = []
    ids = []
    for i in indices(name):
        obs, starts, selection = ref.select(ref.observations[i])
        prediction = ref.adjust_same_starts(obs, starts)
        old = expected[i]
        selection_diff = _compare_prediction(selection, old["selection"], prefix="selection")
        prediction_diff = _compare_prediction(prediction, old["prediction"], prefix="prediction")
        k = np.asarray(obs["K"], dtype=float)
        projection_error = 0.0
        for actual, historic in zip(prediction["candidates"],old["prediction"]["candidates"]):
            def state(candidate):
                return np.r_[candidate["rvec"], candidate["tvec"],
                             np.radians([candidate["theta1_deg"],candidate["theta2_deg"]])]
            uv_actual,_ = project(state(actual),k)
            uv_historic,_ = project(state(historic),k)
            projection_error = max(projection_error,float(np.max(np.abs(uv_actual-uv_historic))))
        rows.append({"frame": i, "frame_key": ref.observations[i]["frame_key"],
                     "starts": len(starts), "same_start_ids": selection["template_ids"] == old["selection"]["template_ids"],
                     "selection_diffs": selection_diff[:10], "prediction_diffs": prediction_diff[:10],
                     "selection_diff_count": len(selection_diff), "prediction_diff_count": len(prediction_diff),
                     "max_projection_error_px":projection_error})
        if name == "fixed20":
            starts_array = np.asarray(starts, dtype=np.float64).reshape(-1, 8)
            states.append(starts_array)
            sizes.append(len(starts_array))
            ids.append(np.asarray(selection["template_ids"], dtype=np.int64))
    if name == "fixed20":
        np.savez_compressed(OUT / "starts_fixed20.npz", frame_indices=np.asarray(indices(name)),
                            frame_keys=np.asarray([r["frame_key"] for r in rows]),
                            counts=np.asarray(sizes),
                            states=np.concatenate(states) if states else np.empty((0,8)),
                            template_ids=np.concatenate(ids) if ids else np.empty(0, dtype=np.int64))
    output = {"set": name, "n": len(rows),
              "same_start_ids": sum(r["same_start_ids"] for r in rows),
              "prediction_exact_within_tolerance": sum(not r["prediction_diff_count"] for r in rows),
              "max_projection_error_px":max(r["max_projection_error_px"] for r in rows),
              "selection_exact_within_tolerance": sum(not r["selection_diff_count"] for r in rows),
              "rows": rows}
    write_json(OUT / f"compare_{name}.json", output)
    return output


def timing(cfg, name="fixed20", rounds=3):
    ref = Reference(_root_config(cfg))
    ids = indices(name)
    for i in TIMING_IDS:
        ref.infer(ref.observations[i])
    rows = []
    for run in range(1, rounds+1):
        for i in ids:
            pred, _, ms = ref.infer(ref.observations[i])
            rows.append({"run": run, "frame_index": i, "total_ms": ms["total_ms"],
                         "input_ms": ms["input_ms"], "select_ms": ms["select_ms"],
                         "adjust_ms": ms["adjust_ms"], "candidates": len(pred["candidates"])})
    path = OUT / f"timing{len(ids)}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {"set": name, "n": len(ids), "rounds": rounds,
               "round_summaries": [{"run": run, **{
                   key+"_p95": float(np.percentile([r[key] for r in rows if r["run"] == run], 95))
                   for key in ("total_ms", "input_ms", "select_ms", "adjust_ms")}}
                   for run in range(1, rounds+1)]}
    write_json(OUT / f"timing{len(ids)}_summary.json", summary)
    return summary


def coordinates(cfg):
    """Run the composed R1 reference after three reversible image transforms."""
    from tools.pose_speedup_v05.baseline import canonical_reference_input
    from tools.pose_speedup_v05.check_canonical_input import coordinates as point_coordinates
    from tools.pose_speedup_v042.reference import adapt, affine, transformed
    from tools.pose_speedup_v041.refine import input_points
    ref = Reference(_root_config(cfg))
    transforms = (("half", affine(.5,.5), [640,360]),
                  ("double", affine(2,2), [2560,1440]),
                  ("crop_pad", affine(1,1,-100,30), [1180,750]))
    rows = []
    for frame in COORD_IDS:
        native_ob = ref.observations[frame]
        native_pred, native_sel, _ = ref.infer(native_ob)
        native_in = canonical_reference_input(native_ob)
        native_data, native_state = input_points(native_in)
        for name, matrix, size in transforms:
            changed = adapt(transformed(native_ob, matrix, size), matrix)
            changed_in = canonical_reference_input(changed)
            changed_data, changed_state = input_points(changed_in)
            pred, sel, _ = ref.infer(changed)
            input_error = float(np.max(np.abs(point_coordinates(native_in)-point_coordinates(changed_in)), initial=0))
            same_consumed = native_state == changed_state and all(
                np.array_equal(native_data[k], changed_data[k])
                for k in ("xy","kind","weight","K","roi")) and native_data["image"] == changed_data["image"]
            n = native_pred["candidates"]; m = pred["candidates"]
            errors = [max(abs(float(x)-float(y)) for x,y in zip(
                a["rvec"]+a["tvec"]+[a["theta1_deg"],a["theta2_deg"]],
                b["rvec"]+b["tvec"]+[b["theta1_deg"],b["theta2_deg"]]))
                for a,b in zip(n,m)]
            diff = max(errors,default=0.0) if len(n)==len(m) else float("inf")
            row = {"frame":frame,"transform":name,"input_error_px":input_error,
                   "same_consumed":same_consumed,
                   "template_ids_equal":native_sel["template_ids"]==sel["template_ids"],
                   "candidate_count_equal":len(n)==len(m),
                   "max_parameter_difference":diff,
                   "pass":same_consumed and input_error<=1e-8 and native_sel["template_ids"]==sel["template_ids"]
                       and len(n)==len(m) and diff<=1e-6}
            rows.append(row)
    with (OUT/"coordinate_checks.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={"n":len(rows),"passed":sum(r["pass"] for r in rows)}
    write_json(OUT/"coordinate_summary.json",summary)
    return summary


class Trace:
    """Diagnostic wrappers are never active for formal timing."""
    def __init__(self):
        self.events = []
        self.qs = []
        self.elapsed = defaultdict(float)
        self.calls = Counter()
        self.stack = []
        self.patches = []

    def patch(self, obj, name, label, q_position=None):
        original = getattr(obj, name)
        def wrapped(*args, **kwargs):
            self.calls[label] += 1
            if q_position is not None:
                q = np.asarray(args[q_position], dtype=float)
                if q.shape == (8,):
                    self.events.append(label)
                    self.qs.append(q.copy())
            frame = [label, time.perf_counter(), 0.0]
            self.stack.append(frame)
            try:
                return original(*args, **kwargs)
            finally:
                dt = time.perf_counter()-frame[1]
                self.stack.pop()
                self.elapsed[label] += dt-frame[2]
                if self.stack:
                    self.stack[-1][2] += dt
        setattr(obj, name, wrapped)
        self.patches.append((obj, name, original))

    def close(self):
        for obj, name, original in reversed(self.patches):
            setattr(obj, name, original)

    def save(self):
        np.savez_compressed(OUT / "trace.npz", labels=np.asarray(self.events),
                            q=np.asarray(self.qs, dtype=np.float64).reshape(-1,8))
        rows = [{"function": k, "calls": self.calls[k],
                 "exclusive_instrumented_ms": self.elapsed[k]*1000} for k in sorted(self.calls)]
        with (OUT / "profile.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        return rows


def profile(cfg):
    import modules.v056.batch_pose as bp
    import modules.v056.geometry_cache as gc
    from tools.pose_speedup_v01.surface_guard import SurfaceGuard
    ref = Reference(_root_config(cfg))
    ids = TIMING_IDS
    for i in ids:
        ref.select(ref.observations[i])
    tracer = Trace()
    # `q` locations are positions in the called function's args; class methods include self.
    specs = [(bp,"_valid","surface_valid",0),
             (bp,"_checked_linearization","checked_linearization",0),
             (bp,"_true_frozen_residual","true_frozen_residual",0),
             (bp,"_frozen_one","analytic_residual",0),
             (bp,"damped_steps","small_matrix",None),
             (bp,"assign","final_or_strict_match",0),
             (bp,"wide_assign","coarse_match",0),
             (bp,"project","project",0), (bp,"visible","visibility",0),
             (SurfaceGuard,"valid","full_surface",None),
             (gc.ExactPoseCache,"get","cached_geometry",1),
             (gc.ExactPoseCache,"assign","cached_match",1),
             (gc,"project","cache_project",0),
             (gc,"visible","cache_visibility",0),
             (gc,"linear_sum_assignment","one_to_one_match",0)]
    for spec in specs:
        tracer.patch(*spec)
    per_frame = []
    try:
        for i in ids:
            current, starts, _ = ref.select(ref.observations[i])
            t0 = time.perf_counter()
            pred = ref.adjust_same_starts(current, starts)
            per_frame.append({"frame": i, "adjust_profiled_ms": (time.perf_counter()-t0)*1000,
                              "coarse_counts": pred.get("stage_counts",{}).get("coarse",{}),
                              "strict_counts": pred.get("stage_counts",{}).get("strict",{})})
    finally:
        tracer.close()
    table = tracer.save()
    totals = Counter()
    for row in per_frame:
        for stage in ("coarse_counts", "strict_counts"):
            totals.update(row[stage])
    out = {"frames": list(ids), "profiled_ms": sum(x["adjust_profiled_ms"] for x in per_frame),
           "counts": dict(totals), "functions": table, "per_frame": per_frame,
           "warning": "function times exclude nested instrumented calls; diagnostic wrappers add overhead, so use timing20.csv for speed"}
    write_json(OUT / "profile.json", out)
    return out


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("inspect", "selfcheck", "profile", "compare", "timing", "coordinates", "plot", "report"))
    parser.add_argument("--config", default=str(WORK / "configs/reference.json"))
    parser.add_argument("--set", default="fixed20", choices=("fixed20","fixed100","dev500","holdout500"))
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.out:
        OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = read_config(args.config)
    if args.mode == "inspect": result = inspect(cfg)
    elif args.mode == "selfcheck": result = gt_selfcheck(cfg)
    elif args.mode == "profile": result = profile(cfg)
    elif args.mode == "compare": result = compare(cfg, args.set)
    elif args.mode == "timing": result = timing(cfg, args.set)
    elif args.mode == "coordinates": result = coordinates(cfg)
    elif args.mode == "plot":
        from .plot_061 import main as plot
        plot(); result={"figure":str(OUT/"timing_and_calls.png")}
    else: result = json.loads((OUT / "profile.json").read_text(encoding="utf-8"))
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","per_frame","functions","fixed100")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
