"""Build and replay the empirical A192 error distribution from real frames.

The bank stores complete per-frame donor patterns.  It deliberately does not
fit a Gaussian: matched residuals, false negatives and false positives remain
jointly tied to the same real frame.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


KINDS = ("center", "vertex")


@dataclass(frozen=True)
class Donor:
    sample_id: str
    video_id: str | None
    kind: str
    roi_low_xy: tuple[float, float]
    roi_side_px: float
    gt_norm: tuple[tuple[float, float], ...]
    residual_xy_roi_norm: tuple[tuple[float, float], ...]
    residual_distance_px: tuple[float, ...]
    matched_gt_indices: tuple[int, ...]
    fn_gt_indices: tuple[int, ...]
    fp_xy_roi_norm: tuple[tuple[float, float], ...]
    fp_confidence: tuple[float, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def _points(record: Mapping, kind: str) -> np.ndarray:
    return np.asarray(
        [p["xy_original_px"] for p in record.get("points", []) if p["kind"] == kind],
        dtype=np.float64,
    ).reshape(-1, 2)


def _pred_points(row: Mapping, kind: str) -> np.ndarray:
    return np.asarray(
        [p["xy_full"] for p in row.get("a192_points", []) if p["kind"] == kind],
        dtype=np.float64,
    ).reshape(-1, 2)


def build_error_bank(rows_path: Path, manifest_path: Path) -> list[Donor]:
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = {
        str(r["sample_id"]): r
        for r in (json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    donors: list[Donor] = []
    for row in rows:
        if int(row.get("roi_count", 0)) != 1:
            continue
        rois = row.get("a192_raw_rois") or []
        if len(rois) != 1:
            continue
        low = np.asarray(rois[0]["low"], dtype=np.float64).reshape(2)
        high = np.asarray(rois[0]["high"], dtype=np.float64).reshape(2)
        side = float(high[0] - low[0])
        if not np.isfinite(side) or side <= 0.0:
            continue
        record = records.get(str(row["sample_id"]))
        if record is None:
            continue
        for kind in KINDS:
            gt = _points(record, kind)
            pred = _pred_points(row, kind)
            gt_norm = (gt - low.reshape(1, 2)) / side if len(gt) else np.empty((0, 2))
            pred_norm = (pred - low.reshape(1, 2)) / side if len(pred) else np.empty((0, 2))
            metrics = row["a192_metrics"][kind]
            matches = metrics.get("matches", [])
            matched_gt = {int(m["gt_index"]) for m in matches}
            matched_pred = {int(m["prediction_index"]) for m in matches}
            residuals: list[tuple[float, float]] = []
            distances: list[float] = []
            matched_indices: list[int] = []
            for match in matches:
                gi = int(match["gt_index"])
                pi = int(match["prediction_index"])
                if gi >= len(gt_norm) or pi >= len(pred_norm):
                    raise ValueError(f"invalid cached match in {row['sample_id']}:{kind}")
                residuals.append(tuple((pred_norm[pi] - gt_norm[gi]).tolist()))
                distances.append(float(match["distance_px"]))
                matched_indices.append(gi)
            fp = pred_norm[[i for i in range(len(pred_norm)) if i not in matched_pred]]
            fp_items = [p for i, p in enumerate([p for p in row.get("a192_points", []) if p["kind"] == kind]) if i not in matched_pred]
            donors.append(Donor(
                sample_id=str(row["sample_id"]),
                video_id=None if row.get("video_id") is None else str(row["video_id"]),
                kind=kind,
                roi_low_xy=tuple(low.tolist()),
                roi_side_px=side,
                gt_norm=tuple(tuple(x) for x in gt_norm.tolist()),
                residual_xy_roi_norm=tuple(residuals),
                residual_distance_px=tuple(distances),
                matched_gt_indices=tuple(matched_indices),
                fn_gt_indices=tuple(i for i in range(len(gt)) if i not in matched_gt),
                fp_xy_roi_norm=tuple(tuple(x) for x in fp.tolist()),
                fp_confidence=tuple(float(p.get("confidence", 0.0)) for p in fp_items),
            ))
    if not donors:
        raise RuntimeError("no single-ROI A192 donors found")
    return donors


def save_error_bank(donors: Sequence[Donor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(d.to_dict(), ensure_ascii=False, allow_nan=False) + "\n" for d in donors),
        encoding="utf-8",
    )


def load_error_bank(path: Path) -> list[Donor]:
    return [Donor(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit_error_bank_replay(
    donors: Sequence[Donor], rows_path: Path, *, tolerance_px: float = 1e-9,
) -> dict:
    """Prove that the donor bank exactly replays the cached A192 metrics."""
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_key = {(d.sample_id, d.kind): d for d in donors}
    aggregate = {
        kind: {"gt": 0, "pred": 0, "matched": 0, "correct2": 0, "correct5": 0}
        for kind in KINDS
    }
    max_distance_error = 0.0
    checked = 0
    for row in rows:
        if int(row.get("roi_count", 0)) != 1 or len(row.get("a192_raw_rois") or []) != 1:
            continue
        for kind in KINDS:
            donor = by_key.get((str(row["sample_id"]), kind))
            if donor is None:
                raise AssertionError(f"missing donor {row['sample_id']}:{kind}")
            cached = row["a192_metrics"][kind]
            reconstructed = np.linalg.norm(
                _as_array(donor.residual_xy_roi_norm) * donor.roi_side_px,
                axis=1,
            )
            expected = np.asarray(
                [float(item["distance_px"]) for item in cached.get("matches", [])],
                dtype=np.float64,
            )
            if reconstructed.shape != expected.shape:
                raise AssertionError(f"match shape mismatch {row['sample_id']}:{kind}")
            if len(expected):
                local_error = float(np.max(np.abs(reconstructed - expected)))
                max_distance_error = max(max_distance_error, local_error)
                if local_error > tolerance_px:
                    raise AssertionError(
                        f"residual replay error {local_error:.3g}px in {row['sample_id']}:{kind}"
                    )
            gt_count = len(donor.gt_norm)
            matched_count = len(donor.residual_xy_roi_norm)
            pred_count = matched_count + len(donor.fp_xy_roi_norm)
            values = {
                "ground_truth_count": gt_count,
                "prediction_count": pred_count,
                "matched_count": matched_count,
                "false_negative_count": len(donor.fn_gt_indices),
                "false_positive_count": len(donor.fp_xy_roi_norm),
                "correct_at_2px": int(np.count_nonzero(reconstructed <= 2.0)),
                "correct_at_5px": int(np.count_nonzero(reconstructed <= 5.0)),
            }
            for name, value in values.items():
                if int(cached[name]) != value:
                    raise AssertionError(
                        f"{name} mismatch {row['sample_id']}:{kind}: {value} != {cached[name]}"
                    )
            target = aggregate[kind]
            target["gt"] += gt_count
            target["pred"] += pred_count
            target["matched"] += matched_count
            target["correct2"] += values["correct_at_2px"]
            target["correct5"] += values["correct_at_5px"]
            checked += 1
    if checked != len(donors):
        raise AssertionError(f"replayed {checked} donors but bank contains {len(donors)}")
    for values in aggregate.values():
        values["pck2"] = values["correct2"] / values["gt"] if values["gt"] else None
        values["pck5"] = values["correct5"] / values["gt"] if values["gt"] else None
        values["f1_5"] = (
            2 * values["correct5"] / (values["gt"] + values["pred"])
            if values["gt"] + values["pred"] else None
        )
    return {
        "status": "PASS",
        "eligible_frames": checked // len(KINDS),
        "donors": checked,
        "max_residual_replay_error_px": max_distance_error,
        "by_kind": aggregate,
    }


def _as_array(values: Sequence[Sequence[float]]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).reshape(-1, 2)


def choose_donor(
    donors: Sequence[Donor], kind: str, gt_count: int, roi_side_px: float,
    rng: np.random.Generator,
) -> Donor:
    candidates = [d for d in donors if d.kind == kind]
    if not candidates:
        raise RuntimeError(f"no donors for {kind}")
    exact = [d for d in candidates if len(d.gt_norm) == gt_count]
    pool = exact or candidates
    side_q = np.quantile([d.roi_side_px for d in candidates], [0.25, .5, .75])
    target_bin = int(np.digitize(roi_side_px, side_q, right=True))
    distance = np.asarray([
        1.0
        + abs(int(np.digitize(d.roi_side_px, side_q, right=True)) - target_bin)
        + abs(len(d.gt_norm) - gt_count)
        for d in pool
    ], dtype=np.float64)
    # Sampling all compatible donors preserves rare empirical FP/FN frames;
    # nearest count/scale still receives the largest probability mass.
    weights = 1.0 / distance
    weights /= weights.sum()
    return pool[int(rng.choice(len(pool), p=weights))]


def choose_donor_frame(
    donors: Sequence[Donor], center_gt_count: int, vertex_gt_count: int,
    roi_side_px: float, rng: np.random.Generator, selection_mode: str = "legacy",
) -> tuple[Donor, Donor, int]:
    """Choose one real frame jointly for center and vertex error patterns.

    ``selection_mode`` decides how the donor population is restricted and
    weighted.  All three modes are kept because every measured dataset has to
    stay reproducible:

    ``legacy`` (default)
        Hard filter to the smallest |count difference|, then weight donors whose
        *ROI side* falls in the same quartile as the target's cube-bbox side.
        Reproduces ``dataset_v1`` bit for bit.
    ``exact_count``
        Same hard count filter, uniform weighting.  The ROI-side quartile was
        comparing the donor's padded ROI side against the target's tight bbox
        side, which is not a like-for-like scale.
    ``empirical``
        2026-09-17, P2.  No count filter and no scale weighting: uniform over the
        whole population.  The count filter was measured to import a systematic
        low-error bias (the donors it keeps carry 0.81x the bank's pooled median
        residual), and for ``C1_localization`` the donor's FN/FP pattern is
        discarded anyway, so the filter bought nothing but bias.  Conditions that
        transfer counts (``C3_joint``) must keep using ``exact_count``.
    """
    grouped: dict[str, dict[str, Donor]] = {}
    for donor in donors:
        grouped.setdefault(donor.sample_id, {})[donor.kind] = donor
    frames = [pair for pair in grouped.values() if set(pair) == set(KINDS)]
    if not frames:
        raise RuntimeError("no complete center/vertex donor frames")
    if selection_mode == "empirical":
        pool = frames
        weights = np.ones(len(pool), dtype=np.float64)
        # Nothing was filtered, so there is no "fell back to a mismatched donor"
        # to report.
        fallback = 0
        weights = weights / weights.sum()
        selected = pool[int(rng.choice(len(pool), p=weights))]
        return selected["center"], selected["vertex"], fallback
    if selection_mode not in {"legacy", "exact_count"}:
        raise ValueError(f"unknown selection_mode {selection_mode!r}")
    distances = np.asarray([
        abs(len(pair["center"].gt_norm) - center_gt_count)
        + abs(len(pair["vertex"].gt_norm) - vertex_gt_count)
        for pair in frames
    ], dtype=np.int64)
    minimum = int(distances.min())
    pool = [pair for pair, distance in zip(frames, distances) if int(distance) == minimum]
    fallback = int(minimum != 0)
    if selection_mode == "legacy":
        all_sides = np.asarray([pair["center"].roi_side_px for pair in frames])
        quartiles = np.quantile(all_sides, [0.25, 0.5, 0.75])
        target_bin = int(np.digitize(roi_side_px, quartiles, right=True))
        bins = np.asarray([
            int(np.digitize(pair["center"].roi_side_px, quartiles, right=True))
            for pair in pool
        ])
        # "Prefer" the same scale quartile without collapsing a rare geometry
        # stratum to one repeatedly replayed frame.
        weights = np.where(bins == target_bin, 4.0, 1.0)
        if not np.any(bins == target_bin):
            fallback += 1
    else:
        weights = np.ones(len(pool), dtype=np.float64)
    weights = weights / weights.sum()
    selected = pool[int(rng.choice(len(pool), p=weights))]
    return selected["center"], selected["vertex"], fallback


def map_donor_residuals(
    donor: Donor, target_gt_norm: np.ndarray, rng: np.random.Generator,
    fill_unmatched: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map one donor pattern onto target GT points.

    Returns residuals for every target point, a target FN mask, FP locations,
    and FP confidences.  Residuals are sampled with replacement only when the
    donor has no one-to-one counterpart.

    ``fill_unmatched`` decides what happens to a target point the donor cannot
    cover (the donor simply has fewer points).  ``False`` leaves it with zero
    displacement, which manufactures noise-free points and drags the injected
    distribution below the empirical one; ``True`` draws a residual from the
    donor's own pool for it, so every target point carries a real empirical
    error.
    """
    target_gt_norm = _as_array(target_gt_norm)
    donor_gt = _as_array(donor.gt_norm)
    residual_pool = _as_array(donor.residual_xy_roi_norm)
    residuals = np.zeros_like(target_gt_norm)
    fn = np.zeros(len(target_gt_norm), dtype=bool)
    # Keep the assignment indices defined for the empty-donor/empty-target
    # corner cases.  Real A192 donors normally contain points, but the error
    # bank must remain total over every valid generated scene.
    ti = np.empty((0,), dtype=int)
    if len(target_gt_norm) and len(donor_gt):
        cost = np.linalg.norm(target_gt_norm[:, None] - donor_gt[None, :, :], axis=2)
        ti, di = linear_sum_assignment(cost)
        donor_fn = set(donor.fn_gt_indices)
        for t, d in zip(ti, di):
            if d in donor_fn:
                fn[t] = True
            elif len(residual_pool):
                # residual_pool is in donor match order, so map by donor index.
                match_pos = list(donor.matched_gt_indices).index(d) if d in donor.matched_gt_indices else int(rng.integers(0, len(residual_pool)))
                residuals[t] = residual_pool[match_pos]
    elif len(target_gt_norm) and len(residual_pool):
        residuals = residual_pool[rng.integers(0, len(residual_pool), size=len(target_gt_norm))]
    if fill_unmatched and len(target_gt_norm) and len(residual_pool):
        covered = set(int(t) for t in ti)
        uncovered = [t for t in range(len(target_gt_norm)) if t not in covered]
        if uncovered:
            residuals[uncovered] = residual_pool[
                rng.integers(0, len(residual_pool), size=len(uncovered))]
    if len(target_gt_norm):
        unmatched = np.ones(len(target_gt_norm), dtype=bool)
        if len(donor_gt):
            unmatched[ti] = False
        # If donor has fewer points, unmatched targets stay present; only the
        # donor's explicit FN pattern is transferred to matched positions.
        fn &= unmatched | fn
    return residuals, fn, _as_array(donor.fp_xy_roi_norm), np.asarray(donor.fp_confidence, dtype=np.float64)
