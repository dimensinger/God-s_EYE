"""Behaviour-preserving thin layer over the frozen white-model IoU evaluation.

Why this file exists (GTR-v1 section 2.2)
-----------------------------------------
``masks_to_sparse``, ``matching_from_iou`` and ``compare_sparse`` are the pure
IoU core of the frozen acceptance rule, but they live in
``a192_pose_iou_validation/white_top5.py`` -- a module that also imports
``core.pose.recovery``, ``core.pose.frame_solver`` and ``fast_adapter``.  Just
importing that module for the three functions pulls in the whole solver stack.

Measured on this workspace (``artifacts/top64_geometry_recall_v2/_scratch_import_probe.py``)::

    import white_top5               -> 40 modules (adds core.pose.*: recovery,
                                       frame_solver, proposals, refinement,
                                       tracker, scheduler, ... + fast_adapter)
    import facelet_score            -> 20 modules (adds solver_adapter,
                                       error_bank, inject_errors, geometry_pnp_color)
    import cubie_visibility         -> 13 modules (scene_generator + renderers)

This layer reproduces the three pure functions *verbatim* and re-implements the
two thin wrappers that only need the renderers, so the evaluation path costs 13
modules instead of 40 and no longer links the solver it is supposed to judge.
``tests/test_judge.py::J00`` asserts the copies agree with the originals
exactly, so "behaviour-preserving" is checked rather than asserted.

Nothing in the legacy package is modified or deleted (section 2.1): the frozen
thresholds, visibility rule and one-to-one identity-free matching are carried
over unchanged.  Section 4: geometry, visibility and the 0.75 / 80 degree
thresholds must not be adjusted here.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from core.metrics.facelet_geometry import build_facelet_geometry, render_facelet_regions
from tools.a192_pose_iou_validation.cubie_visibility import (
    render_facelet_masks_with_cubie_depth,
)

# Frozen acceptance numbers.  Section 4 forbids relaxing these in this layer;
# they are recorded in judge_contract.json so a change is visible in the diff.
IOU_THRESHOLD = 0.75
GRAZING_LIMIT_DEG = 80.0
GRAZING_EPSILON = 1e-10

# Scale 1 is the deciding render; scale 2 is the frozen +-1 native-pixel
# sensitivity probe and never overrides scale 1.
SCALES = (1, 2)


# --------------------------------------------------------------------------
# Pure IoU core -- verbatim from white_top5.py
# --------------------------------------------------------------------------

def masks_to_sparse(masks, shape):
    ids = sorted(masks)
    rows, columns = [], []
    for index, ident in enumerate(ids):
        locations = np.flatnonzero(masks[ident])
        rows.append(np.full(len(locations), index, dtype=np.int32))
        columns.append(locations)
    rr = np.concatenate(rows) if rows else np.empty(0, dtype=int)
    cc = np.concatenate(columns) if columns else np.empty(0, dtype=int)
    matrix = sparse.csr_matrix((np.ones(len(rr), dtype=np.int32), (rr, cc)),
                               shape=(len(ids), int(np.prod(shape))))
    return ids, matrix


def matching_from_iou(matrix, gt_ids, pred_ids):
    """Maximize count of >.75 matches first, then total IoU, with dummy misses."""
    n, m = matrix.shape
    if not n:
        return {'pass': False, 'reason': 'NO_EVALUABLE_GT', 'pairs': []}
    utility = np.zeros((n, m+n), dtype=float)
    utility[:, :m] = (matrix > IOU_THRESHOLD) * (n+1) + matrix
    rr, cc = linear_sum_assignment(-utility)
    pairs = [{'gt_id': int(gt_ids[r]),
              'pred_id': int(pred_ids[c]) if c < m else None,
              'iou': float(matrix[r, c]) if c < m else 0.0} for r, c in zip(rr, cc)]
    return {'pass': all(p['iou'] > IOU_THRESHOLD for p in pairs),
            'min_iou': min(p['iou'] for p in pairs), 'pairs': pairs}


def compare_sparse(gt, pred, eval_ids):
    gids, gm = gt
    pids, pm = pred
    selected = [gids.index(i) for i in eval_ids]
    gm = gm[selected]
    intersection = (gm @ pm.T).toarray().astype(float)
    ga = np.asarray(gm.sum(axis=1)).ravel()
    pa = np.asarray(pm.sum(axis=1)).ravel()
    union = ga[:, None] + pa[None, :] - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    return matching_from_iou(iou, eval_ids, pids)


# --------------------------------------------------------------------------
# Renderer-only wrappers
# --------------------------------------------------------------------------

def output_turn(output: dict, solver: str | None = None):
    """Axis and layer angles a candidate output claims.

    Equivalent to ``facelet_score._output_turn`` for a ``SolveResult`` whose
    ``output`` is this dict.  The frozen solver always names ``axis``
    explicitly, so the ``anonymous_v1`` fallback below never fires for these
    records; it is kept so the two implementations agree on every input.
    """
    axis = output.get("axis")
    if axis not in ("x", "y", "z"):
        axis = "z" if solver == "anonymous_v1" and (
            abs(float(output.get("theta1_deg") or 0.0)) > 1e-9 or
            abs(float(output.get("theta2_deg") or 0.0)) > 1e-9
        ) else None
    theta1 = float(output.get("theta1_deg") or 0.0) if axis is not None else 0.0
    theta2 = float(output.get("theta2_deg") or 0.0) if axis is not None else 0.0
    return axis, theta1, theta2


def render_prediction(scene, output: dict, solver: str | None = None, scale: int = 1):
    axis, theta1, theta2 = output_turn(output, solver)
    K = scene.K * float(scale)
    K[2, 2] = 1.0
    rvec = np.asarray(output["rvec"], dtype=np.float64).reshape(3, 1)
    if not np.isfinite(rvec).all() or not np.isfinite(
            np.asarray(output["tvec"], dtype=np.float64)).all():
        return None, None
    R, _ = cv2.Rodrigues(rvec)
    t = np.asarray(output["tvec"], dtype=np.float64).reshape(3)
    geometry = build_facelet_geometry(
        scene.physical_to_slot,
        active_axis=axis,
        positive_layer_angle_deg=theta1,
        negative_layer_angle_deg=theta2,
    )
    rendered = render_facelet_regions(
        geometry,
        camera_matrix=K,
        rotation_model_to_camera=R,
        translation_model_to_camera=t,
        image_size=(scene.width * scale, scene.height * scale),
    )
    return geometry, rendered


def prepare_gt(scene, scales=SCALES):
    """GT sparse masks plus the GT-determined eval and grazing ids.

    Which GT blocks are evaluated is decided *only* here, from the GT render and
    the GT view angle -- never from what a prediction happens to produce.
    """
    result = {}
    rotation = cv2.Rodrigues(scene.rvec_gt)[0]
    eval_ids: list[int] = []
    grazing: list[int] = []
    for scale in scales:
        K = scene.K.copy()
        K[:2] *= scale
        rendered = render_facelet_regions(
            scene.gt_geometry, camera_matrix=K,
            rotation_model_to_camera=rotation,
            translation_model_to_camera=scene.tvec_gt,
            image_size=(scene.width * scale, scene.height * scale))
        masks = render_facelet_masks_with_cubie_depth(
            scene, scene.gt_geometry, rendered, scene.rvec_gt, scene.tvec_gt, K,
            scale=scale, active_axis=scene.axis,
            positive_layer_angle_deg=scene.theta1_deg,
            negative_layer_angle_deg=scene.theta2_deg)
        # Keep native GT evaluable IDs fixed across scales, including zero-area
        # masks at 2x. Never let prediction decide which GT blocks are evaluated.
        if scale == 1:
            eval_ids = [i for i, mask in masks.items() if mask.any()
                        and rendered.regions_by_physical_id[i].view_angle_deg
                        < GRAZING_LIMIT_DEG - GRAZING_EPSILON]
            grazing = [i for i, mask in masks.items() if mask.any() and i not in eval_ids]
        for ident in eval_ids:
            masks.setdefault(ident, np.zeros((scene.height * scale, scene.width * scale),
                                             dtype=bool))
        result[scale] = masks_to_sparse(masks, (scene.height * scale, scene.width * scale))
    return result, eval_ids, grazing


def score_candidate(scene, candidate: dict, prepared) -> dict:
    """Scale-1 white-model verdict -- the frozen main acceptance rule.

    Equivalent to ``native_iou.score_native``: one render at native resolution,
    compared against the GT masks that ``prepare_gt`` fixed.  This is the
    function the main VERIFIED_HIT count comes from, so it is kept at exactly
    the cost the frozen evaluator paid (``evaluate_dataset`` did one render per
    checked candidate).
    """
    gt = prepared[0][1]      # masks_to_sparse output for scale 1
    ids = prepared[1]
    if not ids:
        return {"pass": False, "reason": "NO_EVALUABLE_GT", "pairs": []}
    output = {key: candidate[key]
              for key in ("rvec", "tvec", "axis", "theta1_deg", "theta2_deg")}
    axis, theta1, theta2 = output_turn(output)
    geometry, rendered = render_prediction(scene, output, scale=1)
    if rendered is None or rendered.status.value != "OK":
        return {"pass": False, "reason": "RENDER_FAILED", "pairs": []}
    masks = render_facelet_masks_with_cubie_depth(
        scene, geometry, rendered, np.asarray(output["rvec"]),
        np.asarray(output["tvec"]), scene.K, scale=1, active_axis=axis,
        positive_layer_angle_deg=theta1, negative_layer_angle_deg=theta2)
    score = compare_sparse(gt, masks_to_sparse(masks, (scene.height, scene.width)), ids)
    score["reason"] = "OK"
    return score


def score_pose(scene, output: dict, gt, solver: str | None = None) -> dict:
    """Two-scale white-model verdict, including the frozen sensitivity probe."""
    gt_masks, eval_ids, grazing = gt
    axis, theta1, theta2 = output_turn(output, solver)
    scores = {}
    for scale in SCALES:
        geometry, rendered = render_prediction(scene, output, solver, scale=scale)
        if rendered is None or rendered.status.value != 'OK':
            return {'pass': False, 'conservative_pass': False, 'reason': 'RENDER_FAILED'}
        K = scene.K.copy()
        K[:2] *= scale
        masks = render_facelet_masks_with_cubie_depth(
            scene, geometry, rendered, np.asarray(output['rvec']),
            np.asarray(output['tvec']), K, scale=scale, active_axis=axis,
            positive_layer_angle_deg=theta1, negative_layer_angle_deg=theta2)
        scores[scale] = compare_sparse(
            gt_masks[scale],
            masks_to_sparse(masks, (scene.height * scale, scene.width * scale)),
            eval_ids)
    a, b = scores[1], scores[2]
    sensitive = a['pass'] != b['pass'] or any(
        (p['iou'] > IOU_THRESHOLD) != (q['iou'] > IOU_THRESHOLD)
        or min(abs(p['iou'] - IOU_THRESHOLD), abs(q['iou'] - IOU_THRESHOLD)) < .01
        for p, q in zip(a['pairs'], b['pairs']))
    return {'pass': a['pass'], 'conservative_pass': a['pass'] and not sensitive,
            'threshold_sensitive': sensitive, 'native': a, 'double': b,
            'eval_ids': eval_ids, 'grazing_ids': grazing}
