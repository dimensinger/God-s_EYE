"""Offline, GT-aware tracing for v0.7.2; never used by online inference.

This module records the *pre-truncation* states of the historical v0.6.7
pipeline.  In particular, ``solve_starts_batch(..., return_teacher_states=True)``
exposes every refined start, including starts removed by its first Top-16 sort.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from . import common as _common  # Install the project's read-only module paths.

from tools.pose_mixed_joint.judge_cache import MemoJudge
from tools.pose_speedup_v041.refine import assign, candidate, in_distance_domain, input_points
from tools.pose_speedup_v05.baseline import canonical_reference_input
from pose_v06.batch_pose_066 import optimize_phase_batch, solve_starts_batch
from pose_v06.model_067 import apply_bounded_update, encode_candidate


def state_from_candidate(item: dict) -> np.ndarray:
    return np.r_[item["rvec"], item["tvec"],
                 np.deg2rad([item["theta1_deg"], item["theta2_deg"]])]


def _json_state(state) -> list[float] | None:
    if state is None:
        return None
    return np.asarray(state, dtype=float).tolist()


def _matching(geometry, state, cfg) -> dict:
    """The original strict score and same-kind visible point assignment."""
    try:
        score, slots, support = geometry.assign(state, "strict", cfg)
        _, visibility = geometry.get(state)
        return dict(cost=float(score), support=int(support),
                    slots=np.asarray(slots, dtype=int).tolist(),
                    visible=int(np.asarray(visibility, dtype=bool).sum()))
    except (ValueError, FloatingPointError, OverflowError) as error:
        return dict(cost=None, support=0, slots=[], visible=0,
                    error=type(error).__name__)


def trace_model_suggestions(pipe, observation: dict, starts: list) -> dict:
    """Replay the frozen 067 acceptance logic with an independent audit trail.

    The returned accepted starts must match ``pipe._suggest`` before this
    trace can be trusted.  GT, frame numbers and history are never read here.
    """
    current_input = canonical_reference_input(observation)
    data, status = input_points(current_input)
    current = [np.asarray(q, dtype=np.float64).copy() for q in starts[:16]]
    if data is None or status == "NO_OBSERVATIONS":
        return dict(input_status=status,
                    starts=[dict(parent_index=i, q_initial=_json_state(q),
                                 q_accepted=_json_state(q), accepted=False,
                                 passes=[]) for i, q in enumerate(current)],
                    proposals=[q.tolist() for q in current])
    geometry = pipe.components.geometry_factory(data)
    guard = pipe.components.surface_guard_factory()
    rows = [dict(parent_index=i, q_initial=_json_state(q), passes=[])
            for i, q in enumerate(current)]
    for pass_index in range(pipe.passes):
        features, indices = [], []
        for i, q in enumerate(current):
            try:
                uv, mask = geometry.get(q)
                features.append(encode_candidate(data, q, uv, mask))
                indices.append(i)
            except (ValueError, FloatingPointError, OverflowError) as error:
                rows[i]["passes"].append(dict(pass_index=pass_index,
                                                accepted=False,
                                                reason="feature_error",
                                                error=type(error).__name__))
        if not features:
            break
        tensors = [torch.from_numpy(np.stack([item[k] for item in features]))
                   for k in range(5)]
        with torch.no_grad():
            outputs = pipe.model(*tensors).numpy()
        for i, raw in zip(indices, outputs):
            parent = current[i]
            trace = dict(pass_index=pass_index, q_before=_json_state(parent),
                         raw_network_delta=np.asarray(raw, float).tolist(),
                         before=_matching(geometry, parent, pipe.short_cfg),
                         accepted=False)
            try:
                proposal = apply_bounded_update(parent, raw)
                trace["q_proposal"] = _json_state(proposal)
                if (not in_distance_domain(proposal, pipe.short_cfg) or
                        not guard.valid(candidate(proposal), "model_proposal")):
                    trace["reason"] = "invalid"
                else:
                    after = _matching(geometry, proposal, pipe.short_cfg)
                    trace["proposal"] = after
                    old = trace["before"]
                    # Identical comparison and tolerance to frozen 067.
                    if (after["support"] > 0 and
                            (after["cost"] < old["cost"] - 1e-10 or
                             old["support"] == 0)):
                        current[i] = proposal
                        trace.update(accepted=True, reason="accepted")
                    else:
                        trace["reason"] = "nonimproving"
            except (ValueError, FloatingPointError, OverflowError) as error:
                trace.update(reason="invalid", error=type(error).__name__)
            rows[i]["passes"].append(trace)
    for i, row in enumerate(rows):
        row["q_accepted"] = _json_state(current[i])
        row["accepted"] = any(item.get("accepted", False) for item in row["passes"])
    # This is a contract check, not an alternative online acceptance rule.
    actual, _, _ = pipe._suggest(starts, data)
    if len(actual) != len(current) or any(
            not np.array_equal(np.asarray(a), b) for a, b in zip(actual, current)):
        raise RuntimeError("Offline suggestion replay differs from frozen 067")
    return dict(input_status=status, starts=rows,
                proposals=[q.tolist() for q in current])


def _solver(pipe, observation: dict, starts: list, cfg: dict) -> dict:
    current = canonical_reference_input(observation)
    return solve_starts_batch(current, starts, cfg,
                              batch_settings=pipe.batch_cfg,
                              components=pipe.components,
                              return_teacher_states=True)


def replay_controls(full_pipe, short_pipe, model_pipe,
                    observation: dict, starts: list, proposal_trace: dict) -> dict:
    """Four plan-required controls on the exact same 16 parent starts."""
    original = [np.asarray(q, float).tolist() for q in starts[:16]]
    proposals = proposal_trace.get("proposals", original)
    if len(proposals) != len(original):
        raise ValueError("Proposal/parent count differs")
    configs = (
        ("R_full", full_pipe, original, full_pipe.pose_cfg),
        ("R_short", short_pipe, original, short_pipe.short_cfg),
        ("M_short", model_pipe, proposals, model_pipe.short_cfg),
        ("M_full", full_pipe, proposals, full_pipe.pose_cfg),
    )
    return {name: _solver(pipe, observation, states, cfg)
            for name, pipe, states, cfg in configs}


def _ranked_pool(teacher_states: list[dict], data: dict, pipe,
                 cfg: dict) -> tuple[list[dict], list[dict]]:
    """Reconstruct the first pool and its Top-16 using the frozen sort."""
    guard = pipe.components.surface_guard_factory()
    pool = []
    for row in teacher_states:
        if not row["valid_parent"]:
            continue
        parent = int(row["parent_index"])
        for source, state in (("parent", row["start"]),
                              ("refined", row["refined"])):
            q = np.asarray(state, float)
            # The frozen batch solver scores its final pool with this exact
            # reference function, even when compiled geometry was used in LM.
            score, _, support = assign(q, data)
            if support:
                pool.append(dict(parent_index=parent, source=source,
                                 cost=float(score), support=int(support),
                                 q=q.tolist()))
    pool.sort(key=lambda item: (item["cost"], item["parent_index"], item["source"]))
    retained, seen = [], set()
    for rank, item in enumerate(pool, 1):
        item["pre_rank"] = rank
        identity = tuple(np.round(item["q"], 10))
        item["duplicate"] = identity in seen
        item["valid_at_final"] = bool(guard.valid(candidate(item["q"]), "final"))
        if item["duplicate"] or not item["valid_at_final"]:
            continue
        seen.add(identity)
        item["dedup_rank"] = len(seen)
        if len(retained) < 16:
            retained.append(item)
    return pool, retained


def isolated_parent_work(observation: dict, pipe, cfg: dict,
                         teacher_states: list[dict]) -> list[dict]:
    """Replay each parent alone to attribute work; verify the final state.

    The frozen batched solver reports aggregate counters only.  These counters
    are explicitly labelled *isolated replay*; the true batched totals remain
    in ``stage_counts``.  A parent is usable for per-parent interpretation only
    if its replay endpoint agrees with the frozen batched endpoint.
    """
    current = canonical_reference_input(observation)
    data, status = input_points(current)
    if data is None or status == "NO_OBSERVATIONS":
        return []
    geometry = pipe.components.geometry_factory(data)
    rows = []
    for item in teacher_states:
        parent = int(item["parent_index"])
        if not item["valid_parent"]:
            rows.append(dict(parent_index=parent, valid_parent=False))
            continue
        start = np.asarray(item["start"], float)
        state = start[None, :].copy()
        coarse = {}
        if cfg.get("coarse", {}).get("enabled", False):
            state, coarse = optimize_phase_batch(
                state, data, cfg, "coarse", batch_settings=pipe.batch_cfg,
                components=pipe.components)
        state, strict = optimize_phase_batch(
            state, data, cfg, "strict", batch_settings=pipe.batch_cfg,
            components=pipe.components)
        original_matching = _matching(geometry, start, cfg)
        refined_matching = _matching(geometry, state[0], cfg)
        frozen = np.asarray(item["refined"], float)
        maximum_difference = float(np.max(np.abs(state[0] - frozen)))
        old_slots = original_matching["slots"]
        new_slots = refined_matching["slots"]
        rows.append(dict(parent_index=parent, valid_parent=True,
                         isolated_replay_matches_batch=maximum_difference <= 1e-8,
                         maximum_state_difference=maximum_difference,
                         coarse_counts=coarse, strict_counts=strict,
                         initial_matching=original_matching,
                         refined_matching=refined_matching,
                         changed_slot_count=sum(a != b for a, b in
                                                zip(old_slots, new_slots))))
    return rows


@dataclass
class StageJudge:
    truth: dict

    def __post_init__(self):
        self.oracle = MemoJudge(self.truth)
        self.rows = {}

    def evaluate(self, q: list[float], stage: str, parent: int,
                 source: str, cost: float | None, rank: int | None) -> dict:
        qv = np.asarray(q, float)
        key = tuple(qv)
        if key not in self.rows:
            item = candidate(qv)
            self.rows[key] = self.oracle(dict(candidates=[item]))["candidates"][0]
        judgment = copy.deepcopy(self.rows[key])
        judgment["judge_rank"] = judgment.pop("rank", None)
        judgment.update(stage=stage, parent_index=parent, source=source,
                        rank=rank, cost=cost, q=qv.tolist())
        return judgment


def judge_trace(truth: dict, observation: dict, starts: list,
                proposal_trace: dict, controls: dict, full_pipe,
                short_pipe, model_pipe) -> tuple[dict, list[dict]]:
    """GT-aware offline diagnosis. Every stage keeps its own denominator."""
    current = canonical_reference_input(observation)
    data, _ = input_points(current)
    judge = StageJudge(truth)
    all_rows = []
    stages = {}
    for name, result in controls.items():
        pipe = model_pipe if name == "M_short" else short_pipe if name == "R_short" else full_pipe
        cfg = pipe.short_cfg if name in ("M_short", "R_short") else pipe.pose_cfg
        if data is None:
            pool, first16 = [], []
        else:
            pool, first16 = _ranked_pool(result["teacher_states"], data, pipe, cfg)
        selected_ids = {id(item) for item in first16}
        stage_rows = []
        for item in pool:
            row = judge.evaluate(item["q"], name + ":pre_first_top16",
                                 item["parent_index"], item["source"],
                                 item["cost"], item["pre_rank"])
            row["first_top16"] = id(item) in selected_ids
            row["eligible_before_cut"] = bool(item["valid_at_final"] and
                                              not item["duplicate"])
            row["dedup_rank"] = item.get("dedup_rank")
            stage_rows.append(row)
        stages[name] = dict(pre_first_pool=len(pool),
                            pre_first_hit=any(r["pass_all"] and
                                              r["eligible_before_cut"]
                                              for r in stage_rows),
                            first_top16_hit=any(r["pass_all"] and r["first_top16"]
                                                for r in stage_rows),
                            first_top16_count=len(first16))
        all_rows.extend(stage_rows)
    for parent, q in enumerate(starts[:16]):
        all_rows.append(judge.evaluate(q, "original_start", parent,
                                       "parent", None, parent + 1))
    for item in proposal_trace.get("starts", []):
        for pass_row in item["passes"]:
            if (pass_row.get("q_proposal") is not None and
                    pass_row.get("reason") != "invalid"):
                all_rows.append(judge.evaluate(
                    pass_row["q_proposal"], "model_raw_proposal",
                    item["parent_index"], pass_row["reason"],
                    (pass_row.get("proposal") or {}).get("cost"), None))
    return stages, all_rows
