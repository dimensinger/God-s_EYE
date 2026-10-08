"""Experimental Top-5 retention and identity-free, one-to-one facelet IoU."""
from dataclasses import dataclass
from unittest.mock import patch
import time
import cv2
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from core.pose import recovery
from core.pose.frame_solver import propose_pose_frame
from core.metrics.facelet_geometry import render_facelet_regions
from .fast_adapter import FastResult, solve_fast
from .facelet_score import render_prediction, _output_turn
from .cubie_visibility import render_facelet_masks_with_cubie_depth


def retain_distinct(candidates, limit=5):
    result = []
    for c in sorted(candidates, key=lambda c: (c.score, c.quartet.key, c.seed.root_index)):
        if not any(recovery._same_state(c.state, p.state) for p in result):
            result.append(c)
        if len(result) == limit:
            break
    return result


def solve_top5(observation, scene):
    reports = []
    def capture(*args, **kwargs):
        report = propose_pose_frame(*args, **kwargs)
        reports.append(report)
        return report
    start = time.perf_counter()
    # Local experiment only; production default retention is unmodified.
    # Run serially: these scoped patches must not be shared with concurrent calls.
    with patch.object(recovery, '_retain_two', retain_distinct), patch(
            'tools.a192_pose_iou_validation.fast_adapter.propose_pose_frame', capture):
        baseline = solve_fast(observation, scene.K, scene.cube_bbox, scene.width, scene.height)
    report = reports[0].recovery
    outputs = []
    if report:
        for c in retain_distinct(list(report.refined) + list(report.pending)):
            state = c.state
            output = {'rvec': cv2.Rodrigues(state.rotation)[0].tolist(),
                'tvec': np.asarray(state.translation).tolist(), 'axis': state.axis,
                'theta1_deg': float(np.degrees(state.theta_rad[0])),
                'theta2_deg': float(np.degrees(state.theta_rad[1]))}
            outputs.append({'rank': len(outputs)+1, 'observation_cost': float(c.score),
                'refined': c.refinement is not None, 'output': output})
    elapsed = 1000 * (time.perf_counter() - start)
    return outputs, {**baseline.diagnostics, 'elapsed_ms_with_top5': elapsed,
                     'candidate_count': len(outputs)}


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
    utility[:, :m] = (matrix > .75) * (n+1) + matrix
    rr, cc = linear_sum_assignment(-utility)
    pairs = [{'gt_id': int(gt_ids[r]),
              'pred_id': int(pred_ids[c]) if c < m else None,
              'iou': float(matrix[r,c]) if c < m else 0.0} for r,c in zip(rr,cc)]
    return {'pass': all(p['iou'] > .75 for p in pairs),
            'min_iou': min(p['iou'] for p in pairs), 'pairs': pairs}


def compare_sparse(gt, pred, eval_ids):
    gids, gm = gt
    pids, pm = pred
    selected = [gids.index(i) for i in eval_ids]
    gm = gm[selected]
    intersection = (gm @ pm.T).toarray().astype(float)
    ga = np.asarray(gm.sum(axis=1)).ravel()
    pa = np.asarray(pm.sum(axis=1)).ravel()
    union = ga[:,None] + pa[None,:] - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union>0)
    return matching_from_iou(iou, eval_ids, pids)


def prepare_gt(scene):
    result = {}
    rotation = cv2.Rodrigues(scene.rvec_gt)[0]
    for scale in (1,2):
        K = scene.K.copy()
        K[:2] *= scale
        rendered = render_facelet_regions(scene.gt_geometry, camera_matrix=K,
            rotation_model_to_camera=rotation, translation_model_to_camera=scene.tvec_gt,
            image_size=(scene.width*scale, scene.height*scale))
        masks = render_facelet_masks_with_cubie_depth(scene, scene.gt_geometry, rendered,
            scene.rvec_gt, scene.tvec_gt, K, scale=scale, active_axis=scene.axis,
            positive_layer_angle_deg=scene.theta1_deg, negative_layer_angle_deg=scene.theta2_deg)
        # Keep native GT evaluable IDs fixed across scales, including zero-area
        # masks at 2x. Never let prediction decide which GT blocks are evaluated.
        if scale == 1:
            eval_ids = [i for i, mask in masks.items() if mask.any()
                        and rendered.regions_by_physical_id[i].view_angle_deg < 80 - 1e-10]
            grazing = [i for i, mask in masks.items() if mask.any() and i not in eval_ids]
        for ident in eval_ids:
            masks.setdefault(ident, np.zeros((scene.height*scale,scene.width*scale),dtype=bool))
        result[scale] = masks_to_sparse(masks, (scene.height*scale, scene.width*scale))
    return result, eval_ids, grazing


def score_pose(scene, output, gt):
    gt_masks, eval_ids, grazing = gt
    result = FastResult('fixed_template_cold', True, output, {})
    axis, t1, t2 = _output_turn(result)
    scores = {}
    for scale in (1,2):
        geometry, rendered = render_prediction(scene, result, scale=scale)
        if rendered is None or rendered.status.value != 'OK':
            return {'pass': False, 'conservative_pass': False, 'reason': 'RENDER_FAILED'}
        K = scene.K.copy()
        K[:2] *= scale
        masks = render_facelet_masks_with_cubie_depth(scene, geometry, rendered,
            np.asarray(output['rvec']), np.asarray(output['tvec']), K, scale=scale,
            active_axis=axis, positive_layer_angle_deg=t1, negative_layer_angle_deg=t2)
        scores[scale] = compare_sparse(gt_masks[scale],
            masks_to_sparse(masks, (scene.height*scale, scene.width*scale)), eval_ids)
    a, b = scores[1], scores[2]
    sensitive = a['pass'] != b['pass'] or any(
        (p['iou'] > .75) != (q['iou'] > .75) or min(abs(p['iou']-.75),abs(q['iou']-.75)) < .01
        for p,q in zip(a['pairs'],b['pairs']))
    return {'pass': a['pass'], 'conservative_pass': a['pass'] and not sensitive,
            'threshold_sensitive': sensitive, 'native': a, 'double': b,
            'eval_ids': eval_ids, 'grazing_ids': grazing}
