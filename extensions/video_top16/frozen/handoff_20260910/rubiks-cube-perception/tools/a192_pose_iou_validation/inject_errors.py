"""Inject paired A192-like point errors into a clean synthetic scene."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .error_bank import Donor, choose_donor_frame, map_donor_residuals
from .scene_generator import Scene


@dataclass(frozen=True)
class PointObservation:
    kind: str
    xy: np.ndarray
    source_id: int | None
    is_false_positive: bool
    confidence: float


@dataclass(frozen=True)
class InjectedObservation:
    centers: tuple[PointObservation, ...]
    vertices: tuple[PointObservation, ...]
    donor_ids: tuple[str, ...]
    fallback_count: int
    false_negative_count: int
    false_positive_count: int
    center_false_negative_count: int = 0
    vertex_false_negative_count: int = 0
    center_false_positive_count: int = 0
    vertex_false_positive_count: int = 0


def _clean_points(scene: Scene, kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind == "center":
        return scene.centers_xy[scene.gt_visible_center_mask], scene.center_ids[scene.gt_visible_center_mask]
    return scene.corners_xy[scene.gt_visible_corner_mask], scene.corner_ids[scene.gt_visible_corner_mask]


def _apply_kind(scene: Scene, kind: str, condition: str, donor: Donor,
                all_donors: list[Donor], rng: np.random.Generator,
                noise_scale: str = "roi_side", fill_unmatched: bool = False
                ) -> tuple[list[PointObservation], str, int, int, int]:
    clean, ids = _clean_points(scene, kind)
    if not len(clean):
        return [], "", 0, 0, 0
    if condition in ("C0_clean",):
        return [PointObservation(kind, p.copy(), int(i), False, 1.0) for p, i in zip(clean, ids)], "clean", 0, 0, 0
    low = np.asarray(scene.cube_bbox[:2], dtype=np.float64)
    side = float(max(scene.cube_bbox[2], scene.cube_bbox[3], 1))
    gt_norm = (clean - low.reshape(1, 2)) / side
    residuals, fn, fp_norm, fp_conf = map_donor_residuals(
        donor, gt_norm, rng, fill_unmatched=fill_unmatched)
    # The global normalisation above is what maps the donor pattern onto this
    # scene's layout; it is scale-invariant and identical in both modes so the
    # point-to-point matching does not move.  ``scale`` is the separate question
    # of how many pixels one normalised unit is worth:
    #
    #   roi_side     (legacy) one target cube-bbox side -- preserves dataset_v1
    #   absolute_px  (2026-09-17) the donor's own ROI side, i.e. the donor's real
    #                pixel residual with no rescaling.  Measured: the A192
    #                residual is an absolute pixel quantity, so any per-scene
    #                rescaling distorts the empirical distribution.
    if noise_scale == "roi_side":
        scale = side
    elif noise_scale == "absolute_px":
        scale = float(donor.roi_side_px)
    else:
        raise ValueError(f"unknown noise_scale {noise_scale!r}")
    add_residual = condition in ("C1_localization", "C3_joint", "C4_center_only", "C5_vertex_only")
    add_count = condition in ("C2_count", "C3_joint", "C4_center_only", "C5_vertex_only")
    # C4/C5 only perturb their named class; the caller passes C1/C2 for the
    # untouched class.  This function receives the final per-kind condition.
    fallback = int(len(donor.gt_norm) != len(clean))
    if add_residual and not add_count and fn.any():
        # C1 keeps every GT point. Positions that were FN in the real donor
        # receive a residual sampled from that same frame/class. Only an empty
        # residual pool falls back to the closest empirical class donor.
        pool = np.asarray(donor.residual_xy_roi_norm, dtype=np.float64).reshape(-1, 2)
        if not len(pool):
            candidates = [d for d in all_donors if d.kind == kind and len(d.residual_xy_roi_norm)]
            if candidates:
                source = min(candidates, key=lambda d: abs(d.roi_side_px - donor.roi_side_px))
                pool = np.asarray(source.residual_xy_roi_norm, dtype=np.float64).reshape(-1, 2)
                fallback += 1
        if len(pool):
            residuals[fn] = pool[rng.integers(0, len(pool), size=int(fn.sum()))]
    if not add_residual:
        residuals[:] = 0.0
    if not add_count:
        fn[:] = False
        fp_norm = np.empty((0, 2), dtype=np.float64)
        fp_conf = np.empty((0,), dtype=np.float64)
    out: list[PointObservation] = []
    for index, (p, ident) in enumerate(zip(clean, ids)):
        if fn[index]:
            continue
        q = p + residuals[index] * scale
        out.append(PointObservation(kind, q.astype(np.float64), int(ident), False, 0.8))
    for p, conf in zip(fp_norm, fp_conf):
        q = low + p * scale
        out.append(PointObservation(kind, q.astype(np.float64), None, True, float(conf)))
    return out, donor.sample_id, fallback, int(fn.sum()), len(fp_norm)


def inject(scene: Scene, condition: str, donors: list[Donor], seed: int,
           noise_scale: str = "roi_side",
           selection_mode: str | None = None) -> InjectedObservation:
    """Inject a donor error pattern into a scene.

    Three knobs, so every measured dataset stays reproducible and the
    2026-09-17 change can be attributed step by step (P2 criteria C3a/C3b):

    ``noise_scale``
        How many pixels one normalised residual unit is worth.  ``roi_side``
        (legacy) uses the target scene's cube-bbox side; ``absolute_px`` uses the
        donor's own ROI side, i.e. its real pixel residual with no rescaling.
    ``selection_mode``
        ``legacy`` (default with ``roi_side``), ``exact_count``, or ``empirical``
        -- see :func:`a192_pose_iou_validation.error_bank.choose_donor_frame`.
    ``fill_unmatched``
        Derived from the mode: under ``empirical`` a target point the donor
        cannot cover receives a residual from the donor's own pool instead of a
        manufactured zero.
    """
    if condition not in {"C0_clean", "C1_localization", "C2_count", "C3_joint", "C4_center_only", "C5_vertex_only"}:
        raise ValueError(condition)
    if noise_scale not in {"roi_side", "absolute_px"}:
        raise ValueError(noise_scale)
    if selection_mode is None:
        selection_mode = "legacy" if noise_scale == "roi_side" else "exact_count"
    if selection_mode not in {"legacy", "exact_count", "empirical"}:
        raise ValueError(selection_mode)
    fill_unmatched = selection_mode == "empirical"
    rng = np.random.default_rng(seed)
    clean_centers, _ = _clean_points(scene, "center")
    clean_vertices, _ = _clean_points(scene, "vertex")
    center_donor = vertex_donor = None
    selection_fallback = 0
    if condition != "C0_clean":
        center_donor, vertex_donor, selection_fallback = choose_donor_frame(
            donors, len(clean_centers), len(clean_vertices),
            float(max(scene.cube_bbox[2], scene.cube_bbox[3], 1)), rng,
            selection_mode=selection_mode,
        )
    if condition == "C4_center_only":
        c_cond, v_cond = "C3_joint", "C0_clean"
    elif condition == "C5_vertex_only":
        c_cond, v_cond = "C0_clean", "C3_joint"
    else:
        c_cond = v_cond = condition
    if condition == "C0_clean":
        centers = [PointObservation("center", p.copy(), int(i), False, 1.0)
                   for p, i in zip(*_clean_points(scene, "center"))]
        vertices = [PointObservation("vertex", p.copy(), int(i), False, 1.0)
                    for p, i in zip(*_clean_points(scene, "vertex"))]
        cd = vd = "clean"; cf = vf = cfn = cfp = vfn = vfp = 0
    else:
        assert center_donor is not None and vertex_donor is not None
        centers, cd, cf, cfn, cfp = _apply_kind(
            scene, "center", c_cond, center_donor, donors, rng, noise_scale,
            fill_unmatched)
        vertices, vd, vf, vfn, vfp = _apply_kind(
            scene, "vertex", v_cond, vertex_donor, donors, rng, noise_scale,
            fill_unmatched)
    return InjectedObservation(
        centers=tuple(centers), vertices=tuple(vertices),
        donor_ids=tuple(
            f"{kind}:{sample_id}"
            for kind, sample_id in (("center", cd), ("vertex", vd))
            if sample_id and sample_id != "clean"
        ),
        fallback_count=selection_fallback + cf + vf,
        false_negative_count=cfn + vfn,
        false_positive_count=cfp + vfp,
        center_false_negative_count=cfn,
        vertex_false_negative_count=vfn,
        center_false_positive_count=cfp,
        vertex_false_positive_count=vfp,
    )
