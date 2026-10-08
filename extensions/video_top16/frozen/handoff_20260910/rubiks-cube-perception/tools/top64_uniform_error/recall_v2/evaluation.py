"""Trusted independent geometry judge (GTR-v1 milestone P1, section 4).

Three results are computed and named separately, because section 4 forbids
letting any one of them stand in for another:

``observation_fit``
    What the solver itself optimises: did a candidate match every observed
    keypoint at ~zero cost.  Purely a fitting diagnostic.  ``point_cost = 0`` is
    not zero pixel error against the truth and is not a hit ([S4][S5]).
``gt_keypoint``
    The section 1.3 exact bottleneck diagnostic, over the whole candidate pool.
    Cheap (projection + matching), so it may look at every candidate the frame
    emitted, whatever the slot count is.
``white_model``
    The frozen acceptance rule, run only on the budgeted candidates.  This is
    the only one that decides VERIFIED_HIT.

Denominator discipline (section 1.2)
------------------------------------
The legacy ``evaluate_dataset`` computes ``hidden = [x for x in all_hidden if
x["frame_key"] in pred]`` and only then checks ``len(hidden) == len(pred)``.
A ground-truth row with no prediction is therefore *silently dropped* and the
denominator shrinks -- the check only catches the opposite direction.  It also
builds ``pred`` with a dict comprehension, so a duplicated ``frame_key`` is
overwritten rather than reported.  Both are fixed here: duplicates are an
error, and every expected frame contributes to the denominator whether or not a
prediction exists for it.  ``verified_hit_rate`` is reported over
``N_expected``, never over the frames that happened to survive.

The frozen budget and audit rule is preserved exactly (budget 4, audit fraction
0.1, seed 2026091700, at most 4 extra audit candidates), and audit-only hits are
counted separately from main hits.

Validity gate (section 4)
-------------------------
"非法状态不会因拟合分数高而命中": an illegal state must not be able to hit
because of a high fit score.  A checked candidate whose
``geometry_metric.candidate_geometry_state`` is invalid is therefore recorded
with ``reason = "INVALID_GEOMETRY"`` and cannot set ``main_pass`` or
``audit_pass``; it cannot even short-circuit the search for a real hit.  The
*selection* rule is deliberately left alone, because section 4 also requires the
original main budget and audit to be preserved -- the gate applies to the verdict
only.  On the frozen dev predictions this gate never fires (all 1246
behind-camera candidates already fail the renderer; see
``artifacts/top64_geometry_recall_v2/p1_invalid_candidates/report.json``), so it
is a no-op on the reproduction of the frozen 104/128 and a real rule everywhere
else.
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np

from tools.top64_uniform_error.fast_geometry import score_candidates, select_for_iou
from tools.top64_uniform_error.generator_adapter import scene_from_gt

from . import geometry_metric as gm
from . import iou_layer

# Frozen evaluation contract (evaluate_dataset defaults).
BUDGET = 4
AUDIT_FRACTION = 0.10
AUDIT_SEED = 2026091700
AUDIT_MAX_EXTRA = 4

VERIFIED_HIT = "VERIFIED_HIT"
UNVERIFIED = "UNVERIFIED"
NO_EVALUABLE_GT = "NO_EVALUABLE_GT"
PREDICTION_MISSING = "PREDICTION_MISSING"
PREDICTION_ERROR = "PREDICTION_ERROR"
GT_MISSING = "GT_MISSING"
INPUT_ERROR = "INPUT_ERROR"

# States that contribute a real geometry verdict to the acceptance count.
EVALUATED_STATES = (VERIFIED_HIT, UNVERIFIED, NO_EVALUABLE_GT)


class DuplicateFrameKey(ValueError):
    """Raised when an input file repeats a frame_key (section 1.2)."""


def read_jsonl(path: Path) -> list[dict]:
    """Read JSONL, refusing duplicate frame_keys instead of overwriting them."""
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number} is not valid JSON: {error}") from error
    seen: dict[str, int] = {}
    for index, record in enumerate(records):
        key = record.get("frame_key")
        if key in seen:
            raise DuplicateFrameKey(
                f"{path}: frame_key {key!r} appears at rows {seen[key]} and {index}; "
                "section 1.2 requires this to be an error, not a silent overwrite")
        seen[key] = index
    return records


def load_manifest(path: Path) -> list[str]:
    """The expected frame_key list, in order.

    Accepts either a JSON array of keys or any JSONL whose records carry
    ``frame_key``, so the frozen GT/observation files can serve directly as the
    manifest without a conversion step that could drift.
    """
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return [str(key) for key in json.loads(text)]
    return [record["frame_key"] for record in read_jsonl(path)]


def _observation_fit(candidates, observation) -> dict | None:
    if observation is None:
        return None
    total = len(observation.get("vertices_xy", [])) + len(observation.get("centers_xy", []))
    support_max = 0
    cost_min = float("inf")
    exact = False
    for candidate in candidates:
        support = candidate.get("observation_support")
        cost = candidate.get("point_cost")
        if isinstance(support, (int, float)) and np.isfinite(support):
            support_max = max(support_max, int(support))
        if isinstance(cost, (int, float)) and np.isfinite(cost):
            cost_min = min(cost_min, float(cost))
        if support == total and isinstance(cost, (int, float)) and cost < 1e-6:
            exact = True
    return {"total_observed": total, "support_max": support_max,
            "support_full": bool(total) and support_max == total,
            "point_cost_min": cost_min if np.isfinite(cost_min) else None,
            "exact_fit": exact,
            "note": "fit-to-observation only; not a truth-match measure"}


def evaluate_frame(prediction, gt_record, observation, *, audit_extra: bool,
                   rng, budget: int = BUDGET) -> dict:
    """Full three-part verdict for one frame.  Never raises on bad content."""
    started = time.perf_counter()
    key = gt_record["frame_key"]
    row = {
        "frame_key": key,
        "condition": gt_record.get("condition"),
        "state": None,
        "error": None,
        "n_candidates": 0,
        "n_valid_candidates": 0,
        "observation_fit": None,
        "gt_keypoint": None,
        "white_model": None,
        "audit_new_hit": False,
        "timings": {},
    }

    try:
        scene = scene_from_gt(gt_record["scene"])
    except Exception as error:  # noqa: BLE001 - recorded per frame
        row["state"] = GT_MISSING
        row["error"] = f"{type(error).__name__}: {error}"
        return row

    candidates = prediction.get("candidates") if prediction else None
    if candidates is None:
        # Not a silent skip: the frame still counts in the denominator.
        row["state"] = PREDICTION_MISSING
        row["observation_fit"] = _observation_fit([], observation)
        return row
    try:
        row["n_candidates"] = len(candidates)
    except TypeError:
        row["state"] = PREDICTION_ERROR
        row["error"] = "candidates is not a sequence"
        return row

    # -- validity, without any access to the truth -------------------------
    # Section 4: geometry validity is decided by the real projection model
    # (``gm.candidate_geometry_state`` -- proper rotation, finite pose, every
    # model point in front of the camera), never by ``t_z > 0`` alone and never
    # by how well the candidate fits the observations.
    validity = [gm.candidate_geometry_state(c, scene.K) for c in candidates]
    validity_by_id = {c.get("candidate_id"): state
                      for c, state in zip(candidates, validity)}
    row["n_valid_candidates"] = sum(1 for v in validity if v["valid"])
    row["invalid_candidate_reasons"] = _count_reasons(validity)

    # -- cheap: GT keypoint bottleneck over the whole candidate pool ---------
    gt_corners = np.asarray(gt_record["scene"]["corners_xy"], dtype=np.float64)
    gt_centers = np.asarray(gt_record["scene"]["centers_xy"], dtype=np.float64)
    row["observation_fit"] = _observation_fit(candidates, observation)
    row["gt_keypoint"] = gm.frame_gt_keypoint_error(
        candidates, gt_corners, gt_centers, scene.K)

    # -- expensive: white-model IoU on the budget only ----------------------
    proxy_started = time.perf_counter()
    scores, status = score_candidates(scene, candidates)
    chosen = select_for_iou(scores, budget)
    proxy_ms = 1000 * (time.perf_counter() - proxy_started)

    extra: list[str] = []
    if audit_extra and status != NO_EVALUABLE_GT:
        ordered = sorted(scores, key=lambda x: (x["boundary_score"], x["center_key"], x["rank"]))
        extra = [x["candidate_id"] for x in ordered if x["candidate_id"] not in chosen][:2]
        remaining = [x["candidate_id"] for x in scores
                     if x["candidate_id"] not in chosen + extra]
        if remaining:
            extra.extend(list(rng.choice(remaining,
                                         size=min(2, len(remaining)), replace=False)))

    iou_started = time.perf_counter()
    checked = []
    rejected_invalid: list[str] = []
    # Recorded up front rather than inside the loop: the loop stops at the first
    # hit, so a later invalid budget candidate would otherwise go unreported.
    invalid_in_budget = [candidate_id for candidate_id in chosen
                         if not (validity_by_id.get(candidate_id) or {}).get("valid",
                                                                            False)]
    main_hit = False
    audit_hit = False
    if status != NO_EVALUABLE_GT:
        prepared = iou_layer.prepare_gt(scene, scales=(1,))
        by_id = {c["candidate_id"]: c for c in candidates}
        for candidate_id in chosen + extra:
            candidate = by_id.get(candidate_id)
            if candidate is None:
                continue
            scope = "main" if candidate_id in chosen else "audit"
            state = validity_by_id.get(candidate_id)
            if state is None or not state["valid"]:
                # Section 4, the gate this milestone owes: an illegal state must
                # not hit because of a high fit score.  Measured on the frozen
                # dev predictions (artifacts/top64_geometry_recall_v2/
                # p1_invalid_candidates/report.json), all 1246 behind-camera
                # candidates also fail the renderer, so this branch is a no-op
                # there -- it is written anyway, because "the renderer happens to
                # reject it" is not a contract the judge may rely on.
                rejected_invalid.append(candidate_id)
                checked.append({"candidate_id": candidate_id,
                                "rank": candidate.get("rank"), "scope": scope,
                                "geometry_valid": False,
                                "invalid_reason": (state or {}).get(
                                    "reason", "UNKNOWN_CANDIDATE"),
                                "score": {"pass": False,
                                          "reason": "INVALID_GEOMETRY",
                                          "pairs": []}})
                continue
            checked.append({"candidate_id": candidate_id,
                            "rank": candidate.get("rank"), "scope": scope,
                            "geometry_valid": True,
                            "score": iou_layer.score_candidate(scene, candidate, prepared)})
            if checked[-1]["score"]["pass"]:
                if candidate_id in chosen:
                    main_hit = True
                else:
                    audit_hit = True
                break

    if status == NO_EVALUABLE_GT:
        row["state"] = NO_EVALUABLE_GT
    else:
        row["state"] = VERIFIED_HIT if main_hit else UNVERIFIED
    row["audit_new_hit"] = bool(audit_hit and not main_hit)
    row["white_model"] = {
        "proxy_status": status,
        "budget_candidate_ids": list(chosen),
        "audit_candidate_ids": list(extra),
        "checked": checked,
        "main_pass": main_hit,
        "audit_pass": audit_hit,
        "eval_ids_count": len(prepared[1]) if status != NO_EVALUABLE_GT else 0,
        "grazing_ids_count": len(prepared[2]) if status != NO_EVALUABLE_GT else 0,
        # The frozen budget and audit selection are preserved unchanged; the gate
        # applies to the verdict only, so a reproduction of the frozen run cannot
        # be moved by it (measured: it never fires on the frozen dev split).
        "validity_gate": {
            "rule": "section 4: candidate_geometry_state(c, K)['valid'] "
                    "is required before a checked candidate may hit",
            "rejected_candidate_ids": rejected_invalid,
            "rejected_count": len(rejected_invalid),
            "invalid_in_budget": invalid_in_budget,
        },
    }
    row["timings"] = {"proxy_ms": proxy_ms,
                      "iou_ms": 1000 * (time.perf_counter() - iou_started),
                      "total_ms": 1000 * (time.perf_counter() - started)}
    return row


def _count_reasons(validity) -> dict:
    counts: dict[str, int] = {}
    for item in validity:
        if not item["valid"]:
            counts[item["reason"]] = counts.get(item["reason"], 0) + 1
    return counts


def jsonable(value):
    """Recursively replace non-finite floats with ``None``.

    ``e_gt`` is ``inf`` exactly when no candidate admitted a feasible one-to-one
    matching -- every candidate invalid, or a point set that cannot be matched.
    That is a real verdict, not missing data, so it is written as ``null`` next
    to an explicit ``*_infinite`` flag rather than smuggled through as a large
    sentinel that a later reader could mistake for a distance.
    """
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def _flag_infinite(row: dict) -> dict:
    gt = row.get("gt_keypoint")
    if isinstance(gt, dict):
        best = gt.get("e_gt_top64")
        gt["e_gt_top64_infinite"] = bool(best is not None and not np.isfinite(best))
    return row


def summarize(rows, n_expected: int) -> dict:
    """Everything the summary reports, recomputed from the per-frame rows.

    ``verified_hit_rate`` divides by ``n_expected`` so a missing prediction
    lowers the score instead of leaving it untouched.
    """
    by_state: dict[str, int] = {}
    for row in rows:
        by_state[row["state"]] = by_state.get(row["state"], 0) + 1
    present = [row for row in rows if row["state"] not in
               (PREDICTION_MISSING, GT_MISSING, PREDICTION_ERROR)]
    evaluated = [row for row in rows if row["state"] in EVALUATED_STATES]
    verified = sum(1 for row in rows if row["state"] == VERIFIED_HIT)
    audit_only = sum(1 for row in rows if row["audit_new_hit"])

    by_condition = {}
    for condition in sorted({str(row.get("condition")) for row in rows}):
        group = [row for row in rows if str(row.get("condition")) == condition]
        by_condition[condition] = {
            "n_expected": len(group),
            "verified_hit": sum(1 for row in group if row["state"] == VERIFIED_HIT),
            "unverified": sum(1 for row in group if row["state"] == UNVERIFIED),
            "no_evaluable_gt": sum(1 for row in group if row["state"] == NO_EVALUABLE_GT),
            "prediction_missing": sum(1 for row in group
                                      if row["state"] == PREDICTION_MISSING),
            "audit_new_hit": sum(1 for row in group if row["audit_new_hit"]),
        }

    errors = [row["frame_key"] for row in rows if row["state"] == PREDICTION_ERROR]
    gt_missing = [row["frame_key"] for row in rows if row["state"] == GT_MISSING]
    return {
        "N_expected": n_expected,
        "N_present": len(present),
        "N_valid": len(evaluated),
        "N_missing": sum(1 for row in rows if row["state"] == PREDICTION_MISSING),
        "N_error": len(errors),
        "N_no_evaluable_gt": sum(1 for row in rows if row["state"] == NO_EVALUABLE_GT),
        "N_gt_missing": len(gt_missing),
        "verified_hit": verified,
        "verified_hit_rate_of_expected": verified / n_expected if n_expected else None,
        "audit_new_hit": audit_only,
        "by_state": by_state,
        "by_condition": by_condition,
        "error_frames": errors,
        "gt_missing_frames": gt_missing,
        "publishable": {
            "ok": not errors and not gt_missing
                  and sum(1 for row in rows if row["state"] == PREDICTION_MISSING) == 0,
            "reason": ("every expected frame has a usable prediction"
                       if not errors and not gt_missing else
                       "error or missing frames present; the acceptance rate is a "
                       "lower bound and must not be published as the frozen figure"),
        },
        "evaluator_config": {"iou_budget": BUDGET, "audit_fraction": AUDIT_FRACTION,
                             "audit_seed": AUDIT_SEED},
    }


def evaluate_dataset(predictions_path: Path, gt_path: Path, output: Path, *,
                     manifest_path: Path | None = None,
                     observations_path: Path | None = None,
                     budget: int = BUDGET, audit_fraction: float = AUDIT_FRACTION,
                     audit_seed: int = AUDIT_SEED,
                     condition: str | None = None,
                     progress: bool = True) -> dict:
    """Run the judge over a whole split and write rows/summary/status."""
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not 0 <= budget <= BUDGET:
        raise ValueError(f"budget must be within [0, {BUDGET}]")
    if not 0.0 <= audit_fraction <= 1.0:
        raise ValueError("audit_fraction must be within [0, 1]")

    gt_records = read_jsonl(gt_path)
    if condition is not None:
        gt_records = [r for r in gt_records if r.get("condition") == condition]
    predictions = {row["frame_key"]: row for row in read_jsonl(predictions_path)}
    observations = ({row["frame_key"]: row for row in read_jsonl(observations_path)}
                    if observations_path else {})

    keys = (load_manifest(manifest_path) if manifest_path
            else [record["frame_key"] for record in gt_records])
    gt_by_key = {record["frame_key"]: record for record in gt_records}
    if len(gt_by_key) != len(gt_records):
        raise DuplicateFrameKey(f"{gt_path} repeats a frame_key")

    # Audit frames are drawn over the manifest, so the draw does not move when a
    # prediction goes missing.
    rng = np.random.default_rng(audit_seed)
    audit_count = round(len(keys) * audit_fraction)
    audit = set(rng.choice(len(keys), size=audit_count, replace=False).tolist()) if audit_count else set()

    output.mkdir(parents=True)
    rows = []
    started = time.perf_counter()
    try:
        with (output / "rows.jsonl").open("x", encoding="utf-8") as stream:
            for index, key in enumerate(keys):
                gt_record = gt_by_key.get(key)
                if gt_record is None:
                    row = {"frame_key": key, "condition": None, "state": GT_MISSING,
                           "error": "manifest key absent from the GT file",
                           "n_candidates": 0, "n_valid_candidates": 0,
                           "observation_fit": None, "gt_keypoint": None,
                           "white_model": None, "audit_new_hit": False, "timings": {}}
                else:
                    try:
                        row = evaluate_frame(predictions.get(key), gt_record,
                                             observations.get(key),
                                             audit_extra=index in audit, rng=rng,
                                             budget=budget)
                    except Exception as error:  # noqa: BLE001 - never drop a frame
                        row = {"frame_key": key, "condition": gt_record.get("condition"),
                               "state": PREDICTION_ERROR,
                               "error": f"{type(error).__name__}: {error}",
                               "traceback": traceback.format_exc(),
                               "n_candidates": 0, "n_valid_candidates": 0,
                               "observation_fit": None, "gt_keypoint": None,
                               "white_model": None, "audit_new_hit": False, "timings": {}}
                rows.append(row)
                stream.write(json.dumps(jsonable(_flag_infinite(row)), ensure_ascii=False,
                                        allow_nan=False, separators=(",", ":")) + "\n")
                stream.flush()
                if progress and (index % 16 == 0 or index == len(keys) - 1):
                    print(json.dumps({"completed": len(rows), "of": len(keys),
                                      "state": row["state"],
                                      "ms": round(row.get("timings", {}).get("total_ms", 0), 1)}),
                          flush=True)
        summary = summarize(rows, len(keys))
        summary["elapsed_s"] = time.perf_counter() - started
        (output / "summary.json").write_text(
            json.dumps(jsonable(summary), ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8")
        (output / "status.json").write_text(
            json.dumps({"state": "COMPLETE", "completed": len(rows)}), encoding="utf-8")
    except BaseException as error:
        (output / "status.json").write_text(
            json.dumps({"state": "FAILED", "completed": len(rows), "error": str(error),
                        "traceback": traceback.format_exc()}), encoding="utf-8")
        raise
    return summary
