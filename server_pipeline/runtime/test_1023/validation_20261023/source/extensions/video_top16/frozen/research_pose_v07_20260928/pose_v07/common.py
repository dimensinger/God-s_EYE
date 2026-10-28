"""Shared, observation-only entry points for the v0.7 comparisons."""
from __future__ import annotations

import copy
import os
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
REPO = ROOT / "handoff_20260910" / "rubiks-cube-perception"
V5 = ROOT / "research_pose_v05_20260927"
V6 = ROOT / "research_pose_v06_20260928"
V041 = ROOT / "research_pose_v041_20260927"
DATA = ROOT / "research_pose_v041_20260927/inputs/size_trial500_d5_20_57mm_f1920"
FINAL = V6 / "artifacts/066/final_config.json"
CHECKPOINT = Path(os.environ.get('GODSEYE_TOP16_ADJUSTER', V6 / "artifacts/067/model/best.pt"))
ART = WORK / "artifacts/071"
for path in (str(REPO), str(V041), str(V5), str(V6)):
    if path not in sys.path:
        sys.path.insert(0, path)

from modules.v057.composition import select_composed
from tools.pose_speedup_v041.refine import candidate, in_distance_domain, input_points
from tools.pose_speedup_v05.baseline import COORD_IDS, TIMING_IDS, canonical_reference_input, fixed_100
from pose_v06.batch_pose_066 import solve_starts_batch
from pose_v06.composition_066 import OPTIONS, Pipeline as FullPipeline
from pose_v06.pipeline_067 import Pipeline as ModelPipeline


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def val256_indices() -> list[int]:
    path = ART / "val256_indices.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        ids = saved["indices"]
    else:
        ids = sorted(int(x) for x in np.random.default_rng(2026092807).choice(1000, 256, replace=False))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"seed": 2026092807, "indices": ids}, indent=2), encoding="utf-8")
    if len(ids) != 256 or len(set(ids)) != 256 or min(ids) < 0 or max(ids) >= 1000:
        raise RuntimeError("VAL256 index list invalid")
    return ids


def val200_indices() -> list[int]:
    """Freeze an unlabeled 200-frame subset of the existing VAL256 results."""
    path = ART / "val200_indices.json"
    source = val256_indices()
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        ids = [int(i) for i in saved["indices"]]
    else:
        # VAL256 indices are ordered by frame_key in the frozen source data.
        selected = np.random.default_rng(2026092809).choice(256, 200, replace=False)
        ids = sorted(source[int(position)] for position in selected)
        saved = {"seed": 2026092809, "source": "val256_indices.json",
                 "indices": ids, "frame_keys": [f"v067_validation:{i:05d}" for i in ids]}
        path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    if len(ids) != 200 or len(set(ids)) != 200 or ids != sorted(ids) or not set(ids) <= set(source):
        raise RuntimeError("VAL200 index list invalid")
    return ids


def dataset_rows(dataset: str) -> tuple[list[dict], list[dict], list[int]]:
    """Return full aligned observations/GT and selected row indices.

    GT is exposed to evaluation callers, never to inference functions below.
    """
    if dataset in ("dev100", "dev500", "fixed20"):
        observations = read_jsonl(DATA / "observations.jsonl")
        gt = read_jsonl(DATA / "hidden_gt.jsonl")
        ids = {"dev100": list(fixed_100()), "dev500": list(range(500)),
               "fixed20": list(TIMING_IDS)}[dataset]
    elif dataset in ("validation", "val256", "val200"):
        base = V6 / "inputs/067/validation"
        observations = sum((read_jsonl(base / f"chunk_{i:03d}/observations.jsonl") for i in range(2)), [])
        gt = sum((read_jsonl(base / f"chunk_{i:03d}/hidden_gt.jsonl") for i in range(2)), [])
        ids = (list(range(1000)) if dataset == "validation" else
               val256_indices() if dataset == "val256" else val200_indices())
    else:
        raise ValueError(dataset)
    expected = 1000 if dataset in ("validation", "val256", "val200") else 500
    if len(observations) != expected or len(gt) != expected or any(
            o["frame_key"] != g["frame_key"] for o, g in zip(observations, gt)):
        raise RuntimeError(f"Unaligned {dataset} dataset")
    if dataset in ("val256", "val200"):
        keys = [observations[i]["frame_key"] for i in range(1000)]
        if keys != sorted(keys):
            raise RuntimeError("VAL256 requires frame_key-sorted input")
    return observations, gt, ids


class ShortWithoutModel(ModelPipeline):
    """Exact v0.6.7 ranking and short adjuster, without model computation."""

    def __init__(self):
        cfg = json.loads(FINAL.read_text(encoding="utf-8"))
        from pose_v06.composition_066 import Options
        FullPipeline.__init__(self, cfg["reference_config"], Options(**cfg["options"]))
        self.passes = 1
        self.short_cfg = copy.deepcopy(self.pose_cfg)
        self.short_cfg["coarse"]["enabled"] = False
        self.short_cfg["refinement"]["outer"] = 1
        self.short_cfg["refinement"]["max_nfev"] = 2

    def _suggest(self, starts: list, data: dict):
        current = [np.asarray(q, dtype=np.float64).copy() for q in starts[:16]]
        geometry = self.components.geometry_factory(data)
        return current, dict(starts=len(current), suggestions=0, accepted=0,
                             rejected_nonimproving=0, rejected_invalid=0,
                             fallback_feature=0), geometry


def make_pipeline(variant: str):
    if variant == "R_full":
        return FullPipeline.from_final_config(FINAL)
    if variant == "R_short":
        return ShortWithoutModel()
    if variant == "M_short":
        return ModelPipeline.from_files(FINAL, CHECKPOINT, 1)
    raise ValueError(variant)


def select_starts(pipe, observation: dict):
    current = canonical_reference_input(observation)
    starts, selection = select_composed(current, pipe.context, OPTIONS, index=pipe.index)
    return current, starts, selection


def infer_from_starts(pipe, observation: dict, starts: list, selection: dict | None = None):
    """Offline same-start replay. `pipe.infer` is the formal full online call.

    Returns the same `(prediction, selection, timings)` schema as `infer`.
    The input `starts` is a sequence of 8-parameter states, never GT poses.
    """
    t0 = perf_counter()
    current = canonical_reference_input(observation)
    t1 = perf_counter()
    if isinstance(pipe, ShortWithoutModel) or isinstance(pipe, ModelPipeline):
        prediction = _short_same_starts(pipe, current, starts)
    else:
        prediction = solve_starts_batch(current, starts, pipe.pose_cfg,
                                       batch_settings=pipe.batch_cfg,
                                       components=pipe.components)
    t2 = perf_counter()
    return prediction, selection or {}, dict(input_ms=(t1-t0)*1000, select_ms=0.0,
                                             adjust_ms=(t2-t1)*1000,
                                             total_ms=(t2-t0)*1000, output_ms=0.0)


def _short_same_starts(pipe, current: dict, starts: list):
    """Replay the v0.6.7 merge for preselected starts, including both cuts."""
    data, status = input_points(current)
    if data is None or status == "NO_OBSERVATIONS" or not starts:
        return solve_starts_batch(current, starts, pipe.short_cfg,
                                 batch_settings=pipe.batch_cfg, components=pipe.components)
    proposals, counts, geometry = pipe._suggest(starts, data)
    corrected = solve_starts_batch(current, proposals, pipe.short_cfg,
                                   batch_settings=pipe.batch_cfg, components=pipe.components)
    guard = pipe.components.surface_guard_factory()
    pool = []
    for rank, q in enumerate(starts[:16]):
        q = np.asarray(q, dtype=float)
        if not in_distance_domain(q, pipe.pose_cfg):
            continue
        original = candidate(q, source="v067_original_parent", parent_index=rank)
        if not guard.valid(original, "original_parent"):
            continue
        score, _, support = geometry.assign(q, "strict", pipe.pose_cfg)
        if support:
            pool.append((score, rank, 0, q, "original_parent"))
    for item in corrected["candidates"]:
        q = np.r_[item["rvec"], item["tvec"],
                  np.deg2rad([item["theta1_deg"], item["theta2_deg"]])]
        pool.append((float(item["observation_cost"]),
                     int(item.get("parent_index", 0)), 1, q, "model_or_short_refine"))
    final, seen = [], set()
    for score, rank, priority, q, source in sorted(pool, key=lambda row: (row[0], row[1], row[2])):
        key = tuple(np.round(q, 10))
        if key in seen:
            continue
        entry = candidate(q, len(final) + 1, source="v067_" + source,
                          parent_index=rank, observation_cost=score)
        if guard.valid(entry, "final"):
            final.append(entry)
            seen.add(key)
        if len(final) == 16:
            break
    corrected["candidates"] = final
    corrected["empty_slots"] = 16 - len(final)
    corrected["status"] = status if final else "NO_SUPPORTED_CANDIDATE"
    corrected["model_counts"] = counts
    return corrected
