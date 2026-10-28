"""Native-image pose output adapter, independent of full20px assets.

Does not load or patch the frozen runtime. Real old cost/diagnostic callbacks
are mandatory so missing groups or incompatible cost units cannot pass quietly.
"""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation
from geometry_bridge import Q, bridge_matrix, full_image_polygon, original_image_contains

AXIS_LAYERS = {'z': ('U', 'D')}

def native_candidate(candidate, rank):
    # Frozen model.py q_project explicitly rotates z-plane rows 0:4/4:8;
    # fast_guard.py rotates VERTICES by their z layer. There is no axis token.
    if candidate.get('axis', 'z') != 'z':
        raise ValueError('Exact both/near32 contract supports only local z layers')
    q = np.asarray(candidate['q'], dtype=float)
    if q.shape != (8,) or not np.isfinite(q).all():
        raise ValueError('Expected finite canonical q with eight values')
    rotation = Q.T @ Rotation.from_rotvec(q[:3]).as_matrix()
    translation = Q.T @ q[3:6]
    native_q = np.r_[Rotation.from_matrix(rotation).as_rotvec(), translation, q[6:]]
    out = deepcopy(candidate)
    out.update(rank=int(rank), q_canonical=q.tolist(), q=native_q.tolist(),
               rvec=native_q[:3].tolist(), tvec=translation.tolist(), axis='z',
               theta1_deg=float(np.degrees(q[6])), theta2_deg=float(np.degrees(q[7])),
               canonical_roi_observation_cost=out.pop('observation_cost', None),
               pose_units='translation_cubie_56_over_3_mm_angles_radians')
    return out

def viewport(original_K, original_wh):
    polygon = full_image_polygon(original_K, original_wh)
    return dict(original_K=np.asarray(original_K).tolist(), original_image_size=list(original_wh),
                canonical_image_polygon=polygon.tolist(),
                canonical_extent_wh=np.ptp(polygon, axis=0).tolist(),
                M=bridge_matrix(original_K, original_wh).tolist(),
                frozen_runtime_native_viewport_supported=False)

def native_result(observation, canonical_prediction, *, cost_evaluator, diagnoser):
    """Callbacks must run the original real-observation matching/group logic.

    cost_evaluator(observation, native_candidate) returns the old observation
    cost from actual prepare_observation/input_points/cv.assign with rho cap
    cv.LAMBDA=256. diagnoser is the original PoseRuntime.diagnose callback.
    Candidate order is retained; adapters do not rerank or insert candidates.
    """
    prediction = deepcopy(canonical_prediction)
    candidates = []
    for rank, candidate in enumerate(prediction.get('candidates', []), 1):
        c = native_candidate(candidate, rank)
        cost = float(cost_evaluator(observation, c))
        if not np.isfinite(cost):
            raise ValueError('Original observation matching returned nonfinite cost')
        c['observation_cost'] = cost
        candidates.append(c)
    prediction['candidates'] = candidates
    diagnostics = diagnoser(observation, prediction)
    if candidates:
        if not diagnostics.get('groups'):
            raise ValueError('Real candidate groups required for original reliability checks')
        descriptions = {int(c['rank']): c for c in diagnostics.get('candidates', [])}
        if set(descriptions) != set(range(1, len(candidates) + 1)):
            raise ValueError('Original diagnostics required for every candidate')
        for c in candidates:
            d = descriptions[c['rank']]
            counts = d.get('corner_count_per_layer')
            if counts is None or len(counts) != 2 or 'constrainable_layer_count' not in d:
                raise ValueError('Real matched corner/layer counts required')
        top = descriptions[1]
        unreliable = [name for name, count in zip(AXIS_LAYERS['z'], top['corner_count_per_layer']) if not count]
    else:
        unreliable = None
    return dict(prediction=prediction, diagnostics=diagnostics,
                unreliable_layers=unreliable,
                original_viewport=viewport(observation['K'], observation['image_size']))

def apply_native_pose(obs, result, *, reliability_assessor):
    """Populate actual D fields only after the original reliability assessment."""
    candidates = result['prediction']['candidates']
    obs.pose_candidates = candidates
    obs.pose_reliability = reliability_assessor(result['prediction'], result['diagnostics'])
    obs.rvec = obs.tvec = obs.axis = obs.theta1_deg = obs.theta2_deg = None
    obs.unreliable_layers = None
    obs.refined_corners = None if obs.corners_2d is None else obs.corners_2d.copy()
    if candidates:
        c = candidates[0]
        obs.rvec = np.asarray(c['rvec']).reshape(3, 1)
        obs.tvec = np.asarray(c['tvec']).reshape(3, 1)
        obs.axis = c['axis']
        obs.theta1_deg, obs.theta2_deg = c['theta1_deg'], c['theta2_deg']
        obs.unreliable_layers = set(result['unreliable_layers'])
