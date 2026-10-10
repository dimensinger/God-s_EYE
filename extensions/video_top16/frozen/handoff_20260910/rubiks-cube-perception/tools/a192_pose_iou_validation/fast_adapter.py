"""Fixed-template cold-start adapter. Never reads corner IDs or GT pose."""
from dataclasses import dataclass
import time
import cv2
import numpy as np
from core.pose.frame_solver import propose_pose_frame
from core.pose.directional_start import CubeSearchBox
from core.pose.observations import isotropic_candidate
from core.pose.refinement import CameraModel


@dataclass(frozen=True)
class FastResult:
    solver: str
    success: bool
    output: dict
    diagnostics: dict


def solve_fast(observation, K, bbox, width, height, *, count_only=False):
    # Center IDs are the declared oracle-color boundary. Corners stay anonymous;
    # source_id, false-positive flags and the scene's hidden pose are not inputs.
    candidates = []
    for item in (*observation.centers, *observation.vertices):
        x, y = item.xy
        if not (0 <= x < width and 0 <= y < height):
            continue
        if item.kind == 'center' and item.is_false_positive:
            continue  # explicitly optimistic center-FP boundary
        hard = int(item.source_id) if item.kind == 'center' else None
        probability = None
        if hard is not None:
            probability = np.zeros(14)
            probability[hard] = 1
        candidates.append(isotropic_candidate(
            candidate_id=len(candidates), xy_full_px=item.xy,
            kind='center' if item.kind == 'center' else 'corner',
            sigma_reference_px=2.0, detector_confidence=item.confidence,
            identity_probability=probability, hard_identity=hard,
            source='empirical_a192_validation', timestamp_s=0.0))
    start = time.perf_counter()
    kwargs = {'clock': lambda: 0.0} if count_only else {}
    report = propose_pose_frame(candidates, CameraModel(K), frame_id=0,
        measurement_timestamp_s=0.0, box=CubeSearchBox(tuple(bbox), 0.0, 'shared_GT_bbox'),
        facelet_state_id='shared_discrete_state', native=True, **kwargs)
    elapsed = 1000 * (time.perf_counter() - start)
    recovery = report.recovery
    diagnostics = {
        'route': report.route, 'status': report.status,
        'branch': report.cold.branch if report.cold else None,
        'elapsed_ms': elapsed, 'count_only_diagnostic': count_only,
        'full_calls': report.budget.full_calls_used,
        'refinements': report.budget.full_refinements_used,
        'deadline_exceeded': report.deadline_exceeded,
        'algebraic_failures': recovery.algebraic_failures if recovery else 0,
        'physical_seeds': recovery.physical_seed_count if recovery else 0,
        'refined_candidates': len(recovery.refined) if recovery else 0,
        'pending_candidates': len(recovery.pending) if recovery else 0,
        'stage_timings_ms': report.budget.stage_timings_ms,
        'online_gate_calibrated': False,
    }
    if not recovery or not recovery.refined:
        return FastResult('fixed_template_cold', False, {}, diagnostics)
    # Production recovery sorts by full-observation cost; no GT chooses a root.
    state = recovery.refined[0].state
    output = {'rvec': cv2.Rodrigues(state.rotation)[0],
              'tvec': np.asarray(state.translation), 'axis': state.axis,
              'theta1_deg': float(np.degrees(state.theta_rad[0])),
              'theta2_deg': float(np.degrees(state.theta_rad[1]))}
    valid = all(np.all(np.isfinite(v)) for k, v in output.items() if k != 'axis')
    return FastResult('fixed_template_cold', bool(valid and output['tvec'][2] > 0), output, diagnostics)
