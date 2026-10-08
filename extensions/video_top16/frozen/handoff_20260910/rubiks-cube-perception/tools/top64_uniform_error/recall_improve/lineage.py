"""GTR-R1 stage lineage: pure observation, never a control-flow input.

The plan (section 5.1) requires an S0-S7 lineage for every frame, and is explicit
that this must be a thin layer that changes no candidate value, no ranking and no
tie-break rule.  Everything here is therefore write-only:

* :class:`LineageWriter` appends JSONL per stage and owns no solver state;
* :func:`stable_id` derives the lineage identity from the normalised input
  fingerprint, the provenance key and the parent id -- it is *not* the emitted
  ``candidate_id`` (that one stays exactly as the frozen solver computes it, a
  sha1 of the pose bytes), so tracing cannot move the output.

Stage tags follow the plan:

===========  ==================================================================
``S0``       scheduling: quartets, orbits, tasks, budget, early stop
``S1``       root return: per-system counts and per-root numerical status
``S2S3``     physical recovery *and* initial pool entry (one record per created
             candidate, because the recovery act is what creates the pool item;
             the merge is recorded here rather than doubling the data)
``S3_prune`` a prune event with the ids it dropped
``S4``       refine-seed selection and dedup outcome for every pool item
``S5``       refine parent -> child, convergence and the old-objective proxy
``S6``       dedup, final 16 and the evicted pool candidates
``S7``       verification verdict, attached later by the isolated evaluator
===========  ==================================================================
"""
from __future__ import annotations

import hashlib
import json
import pathlib

STAGES = ("S0", "S1", "S2S3", "S3_prune", "S4", "S5", "S6", "S7")

STAGE_FILES = {
    "S0": "S0_schedule.jsonl",
    "S1": "S1_roots.jsonl",
    "S2S3": "S2S3_initial_candidates.jsonl",
    "S3_prune": "S3_prune_events.jsonl",
    "S4": "S4_refine_selection.jsonl",
    "S5": "S5_refine.jsonl",
    "S6": "S6_final_selection.jsonl",
    "S7": "S7_verification.jsonl",
}


def stable_id(input_fingerprint: str, source: str, source_key, parent_id: str = "") -> str:
    """Lineage identity: normalised input fingerprint + provenance + parent."""
    blob = json.dumps([input_fingerprint, str(source), str(source_key), parent_id],
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def input_fingerprint(record: dict) -> str:
    """Deterministic fingerprint of the *canonical* observation a frame was solved on.

    Uses only fields the solver actually reads, so the same fingerprint can be
    recomputed by the isolated evaluator without importing solver state.
    """
    import numpy as np

    vertices = np.asarray(record["vertices_xy"], dtype=float).reshape(-1, 2)
    centers = np.asarray(record["centers_xy"], dtype=float).reshape(-1, 2)
    payload = {
        "K": np.asarray(record["K"], dtype=float).round(12).tolist(),
        "image_size": list(record["image_size"]),
        "vertices": vertices.round(9).tolist(),
        "centers": centers.round(9).tolist(),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _jsonable(value):
    import numpy as np

    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    return value


class LineageWriter:
    """Append-only writer.  ``emit`` is the only method the solver calls."""

    def __init__(self, directory: pathlib.Path, frame_key: str, enabled: bool = True):
        self.directory = pathlib.Path(directory)
        self.frame_key = frame_key
        self.enabled = enabled
        self.counts = {stage: 0 for stage in STAGES}
        self._handles: dict[str, object] = {}
        if self.enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    def _handle(self, stage: str):
        handle = self._handles.get(stage)
        if handle is None:
            handle = (self.directory / STAGE_FILES[stage]).open("a", encoding="utf-8")
            self._handles[stage] = handle
        return handle

    def emit(self, stage: str, payload: dict) -> None:
        if not self.enabled:
            return
        record = {"stage": stage, "frame_key": self.frame_key}
        record.update(_jsonable(payload))
        handle = self._handle(stage)
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.counts[stage] += 1

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def item_summary(item: dict, *, geometry=None, legal_fn=None) -> dict:
    """Compact, value-preserving description of one pool item.

    Carries the pose itself (``rvec``/``tvec``/layer angles) and the same
    ``candidate_id`` the solver emits, so the offline evaluator can compute a GT
    diagnosis for **every** stage -- pre-prune pool, retained pool, refined
    children and the final 16 -- instead of only for what was emitted.
    """
    import hashlib as _hashlib

    import numpy as _np

    match = item["match"]
    q = _np.asarray(item["q"], dtype=float)
    summary = {
        # The raw 8-vector, so an arm can start from *exactly* the saved state.
        # Recovering it from the rounded degree fields moves a few poses by one
        # ulp, and candidate_id hashes the pose bytes, so the round trip is not
        # good enough for a paired comparison.
        "q": [float(x) for x in q],
        "rvec": [float(x) for x in q[:3]],
        "tvec": [float(x) for x in q[3:6]],
        "theta1_deg": float(_np.degrees(q[6])),
        "theta2_deg": float(_np.degrees(q[7])),
        "candidate_id": _hashlib.sha1(
            _np.ascontiguousarray(q).view(_np.uint8)).hexdigest()[:16],
        "support_vertices": int(match.vertices.correct_count),
        "support_centers": int(match.centers.correct_count),
        "support_total": int(match.vertices.correct_count + match.centers.correct_count),
        "point_cost": float(item["cost"]),
        "max_residual_px": float(item["max_residual_px"]),
        "source": item["source"],
        "source_key": str(item["source_key"]),
        "refined": bool(item.get("refined", False)),
        "nfev": int(item.get("nfev", 0)),
        "align": None if item.get("align") is None else float(item["align"]),
    }
    if legal_fn is not None and geometry is not None:
        summary["legal"] = bool(legal_fn(item, geometry))
    return summary
