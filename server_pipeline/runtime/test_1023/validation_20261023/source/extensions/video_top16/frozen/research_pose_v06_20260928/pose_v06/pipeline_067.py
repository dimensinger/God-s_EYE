"""Optional model-assisted pose entry with exact geometric acceptance checks."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from modules.v057.composition import select_composed
from tools.pose_speedup_v041.refine import candidate, in_distance_domain, input_points
from tools.pose_speedup_v05.baseline import canonical_reference_input

from .batch_pose_066 import solve_starts_batch
from .composition_066 import OPTIONS, Options, Pipeline as DeterministicPipeline
from .model_067 import CandidateCorrection, apply_bounded_update, encode_candidate


class Pipeline(DeterministicPipeline):
    """A single-observation CPU pipeline; no GT or frame-index routing."""

    @classmethod
    def from_files(cls, final_config: str | Path, checkpoint: str | Path,
                   passes: int = 1):
        cfg = json.loads(Path(final_config).read_text(encoding="utf-8"))
        if cfg.get("status") != "frozen_after_500_quality_60_coordinate_3x500_timing":
            raise ValueError("Requires the frozen v0.6.6 configuration")
        return cls(Path(__file__).resolve().parents[2] / cfg["reference_config"], Options(**cfg["options"]),
                   checkpoint, passes)

    def __init__(self, reference_config: str | Path, options: Options,
                 checkpoint: str | Path, passes: int = 1):
        super().__init__(reference_config, options)
        if passes not in (1, 2):
            raise ValueError("Only one or two shared-weight model passes are allowed")
        self.passes = passes
        self.model = CandidateCorrection().eval()
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        torch.set_num_threads(1)
        self.short_cfg = copy.deepcopy(self.pose_cfg)
        self.short_cfg["coarse"]["enabled"] = False
        self.short_cfg["refinement"]["outer"] = 1
        self.short_cfg["refinement"]["max_nfev"] = 2

    def _suggest(self, starts: list, data: dict):
        guard = self.components.surface_guard_factory()
        geometry = self.components.geometry_factory(data)
        current = [np.asarray(q, dtype=np.float64).copy() for q in starts[:16]]
        counts = dict(starts=len(current), suggestions=0, accepted=0,
                      rejected_nonimproving=0, rejected_invalid=0,
                      fallback_feature=0)
        for _ in range(self.passes):
            features, indices = [], []
            for i, q in enumerate(current):
                try:
                    uv, mask = geometry.get(q)
                    features.append(encode_candidate(data, q, uv, mask))
                    indices.append(i)
                except (ValueError, FloatingPointError, OverflowError):
                    counts["fallback_feature"] += 1
            if not features:
                break
            batched = [torch.from_numpy(np.stack([item[k] for item in features]))
                       for k in range(5)]
            with torch.no_grad():
                raw = self.model(*batched).numpy()
            for index, correction in zip(indices, raw):
                parent = current[index]
                counts["suggestions"] += 1
                try:
                    proposal = apply_bounded_update(parent, correction)
                    if (not in_distance_domain(proposal, self.short_cfg) or
                            not guard.valid(candidate(proposal), "model_proposal")):
                        counts["rejected_invalid"] += 1
                        continue
                    old_cost, _, old_support = geometry.assign(parent, "strict", self.short_cfg)
                    new_cost, _, new_support = geometry.assign(proposal, "strict", self.short_cfg)
                    if new_support > 0 and (new_cost < old_cost - 1e-10 or
                                            old_support == 0):
                        current[index] = proposal
                        counts["accepted"] += 1
                    else:
                        counts["rejected_nonimproving"] += 1
                except (ValueError, FloatingPointError, OverflowError):
                    counts["rejected_invalid"] += 1
        return current, counts, geometry

    def infer(self, observation: dict):
        begin = perf_counter()
        current = canonical_reference_input(observation)
        input_done = perf_counter()
        starts, selection = select_composed(
            current, self.context, OPTIONS, index=self.index)
        selected = perf_counter()
        data, status = input_points(current)
        if data is None or status == "NO_OBSERVATIONS" or not starts:
            prediction = solve_starts_batch(
                current, starts, self.short_cfg,
                batch_settings=self.batch_cfg, components=self.components)
            end = perf_counter()
            return prediction, selection, dict(input_ms=(input_done - begin)*1000,
                                               select_ms=(selected - input_done)*1000,
                                               adjust_ms=(end - selected)*1000,
                                               total_ms=(end - begin)*1000,
                                               output_ms=0.)
        proposals, counts, geometry = self._suggest(starts, data)
        corrected = solve_starts_batch(current, proposals, self.short_cfg,
                                       batch_settings=self.batch_cfg,
                                       components=self.components)
        # Keep every original parent as an independent explanation, even when
        # its model proposal was accepted and another candidate outranks it.
        guard = self.components.surface_guard_factory()
        pool = []
        for rank, q in enumerate(starts[:16]):
            q = np.asarray(q, dtype=float)
            if not in_distance_domain(q, self.pose_cfg):
                continue
            original = candidate(q, source="v067_original_parent",
                                 parent_index=rank)
            if not guard.valid(original, "original_parent"):
                continue
            score, _, support = geometry.assign(q, "strict", self.pose_cfg)
            if support:
                pool.append((score, rank, 0, q, "original_parent"))
        for item in corrected["candidates"]:
            q = np.r_[item["rvec"], item["tvec"],
                      np.deg2rad([item["theta1_deg"], item["theta2_deg"]])]
            pool.append((float(item["observation_cost"]),
                         int(item.get("parent_index", 0)), 1, q, "model_or_short_refine"))
        final, seen = [], set()
        for score, rank, priority, q, source in sorted(
                pool, key=lambda row: (row[0], row[1], row[2])):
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
        end = perf_counter()
        return corrected, selection, dict(input_ms=(input_done - begin)*1000,
                                          select_ms=(selected - input_done)*1000,
                                          adjust_ms=(end - selected)*1000,
                                          total_ms=(end - begin)*1000,
                                          output_ms=0.)
