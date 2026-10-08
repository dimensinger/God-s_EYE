"""Noise-tolerant experimental adapter over the complete D4 orbit inventory."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .d4_adapter import _modules, _solver_constants
from .robust_d4_matching import match_anonymous
from .robust_d4_refine import project_state, refine_state
from .candidate_cover import select_covering_candidates, facelet_descriptor
from .bbox_constraint import bbox_evidence


@dataclass(frozen=True)
class RobustD4Config:
    near_real_relative: float = 1e-6
    initial_angle_margin_deg: float = 20.0
    vertex_sigma_px: float = 3.0
    center_sigma_px: float = 3.0
    huber_delta: float = 2.0
    dummy_z: float = 5.0
    initial_limit: int = 48
    final_limit: int = 5
    initial_geometry_separation_px: float = 0.2
    final_geometry_separation_px: float = 0.5
    max_outer: int = 5
    max_nfev: int = 50
    exact_initial_stop_cost: float = 1e-12
    deadzone_z: float = 0.0
    saturation_radius_px: float = 3.0
    correct_radius_px: float = 5.0
    route_mode: str = "first"
    coverage_score_slots: int = 48
    bbox_weight: float = 0.0
    bbox_format: str = "xywh"
    bbox_center_fraction: float = 0.02
    bbox_min_center_px: float = 3.0
    bbox_log_scale_sigma: float = 0.05
    selection_strategy: str = "cover"
    record_preselection: bool = False
    record_selection_comparison: bool = False


def _solve_square_roots(system, projective, bank, route_mode):
    if route_mode == "first":
        solved, _ = projective.solve_projective_template_full(
            system, bank=bank, native=True)
        return [solved.roots]
    if route_mode != "unique_omitted":
        raise ValueError(f"unknown route_mode: {route_mode}")
    native = __import__("native.cube_polish", fromlist=["polish"])
    roots_by_route = []
    completed_omissions = set()
    last_errors = []
    for plan in bank.geometry.plans(system):
        if plan.omitted in completed_omissions:
            continue
        templates = bank.by_signature.get(plan.signature, ())
        if not templates:
            continue
        try:
            coefficients, depth = projective.reduced_coefficients(system, plan, 16.0)
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            last_errors.append(str(error))
            continue
        if np.max(abs(coefficients[~plan.support]), initial=0.0) > 1e-10:
            continue
        for template in templates:
            try:
                depths, _, _ = projective.solve_depths(coefficients, plan, template)
                roots = projective.recover_roots(plan, depths, depth, 16.0)
                native.polish(system, plan, roots, 1e-7)
                roots_by_route.append(roots)
                completed_omissions.add(plan.omitted)
                break
            except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError,
                    FloatingPointError) as error:
                last_errors.append(str(error))
    if not roots_by_route:
        raise RuntimeError("all unique omitted-equation routes failed: "+
                           "; ".join(last_errors[-4:]))
    return roots_by_route


def _geometry_distance(left, right):
    values = np.linalg.norm(left[:, None]-right[None, :], axis=2)
    rows, columns = linear_sum_assignment(values)
    return float(np.max(values[rows, columns]))


def _distinct(items, limit, tolerance):
    kept = []
    def sort_key(item):
        match = item.get("match")
        correct = (match.vertices.correct_count+match.centers.correct_count
                   if match is not None else 0)
        return (-correct, item["cost"], x_stage(item), item["source_key"])

    def x_stage(item):
        # Equal saturated scores do not depend on sub-3px distance. Preserve
        # the algebraic initial state before its optional refinement variant.
        return 0 if not item.get("refined", False) else 1

    for item in sorted(items, key=sort_key):
        if any(_geometry_distance(item["projected_vertices"], old["projected_vertices"]) <= tolerance
               and _geometry_distance(item["projected_centers"], old["projected_centers"]) <= tolerance
               for old in kept):
            continue
        kept.append(item)
        if len(kept) >= limit:
            break
    return kept


def _candidate_q(quotient_rvec, tvec, theta1_deg, theta2_deg):
    quotient_rotation, _ = cv2.Rodrigues(np.asarray(quotient_rvec).reshape(3, 1))
    angle = math.radians(theta1_deg)
    c, s = math.cos(angle), math.sin(angle)
    rotation_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rvec, _ = cv2.Rodrigues(quotient_rotation @ rotation_z)
    return np.concatenate((rvec.reshape(3), np.asarray(tvec).reshape(3),
                           np.radians([theta1_deg, theta2_deg])))


def _pool_record(item, pool_index):
    q = item["q"]
    match = item["match"]
    return {
        "pool_index": int(pool_index),
        "observation_cost": float(item["cost"]),
        "refined": bool(item.get("refined", False)),
        "output": {"rvec": q[:3].reshape(3, 1).tolist(),
                   "tvec": q[3:6].reshape(3, 1).tolist(), "axis": "z",
                   "theta1_deg": float(np.degrees(q[6])),
                   "theta2_deg": float(np.degrees(q[7]))},
        "source_key": [list(item["source_key"][0]),
                       *[int(value) for value in item["source_key"][1:]]],
        "point_correctness": {
            "vertex_correct_count": int(match.vertices.correct_count),
            "center_correct_count": int(match.centers.correct_count)},
    }


def solve_robust_d4(vertices_xy, centers_xy, K, *, image_size,
                    vertex_cov=None, center_cov=None, vertex_conf=None,
                    center_conf=None, detector_bbox=None, config=None):
    """Return ranked full-pose candidates without consuming identities or GT."""
    del image_size, vertex_cov, center_cov, vertex_conf, center_conf
    cfg = config if isinstance(config, RobustD4Config) else RobustD4Config(**(config or {}))
    call_start = time.perf_counter()
    vertices = np.asarray(vertices_xy, dtype=np.float64).reshape(-1, 2)
    centers = np.asarray(centers_xy, dtype=np.float64).reshape(-1, 2)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    if len(vertices) < 4 or not len(centers):
        return [], {"status": "INSUFFICIENT_POINTS", "vertex_count": len(vertices),
                    "center_count": len(centers), "config": asdict(cfg),
                    "elapsed_ms": 1000*(time.perf_counter()-call_start)}
    unknown, projective, geometry = _modules()
    bank, orbits = _solver_constants()
    bearings_function = __import__("cube_pnp_polynomial").image_bearings
    prototype = __import__("cube_pnp_prototype")
    start = time.perf_counter()
    initial = []
    diagnostics = {"status": "OK", "vertex_count": len(vertices),
        "center_count": len(centers), "quartets": 0, "algebraic_solves": 0,
        "algebraic_failures": 0, "square_roots": 0, "near_real_roots": 0,
        "successful_square_routes": 0,
        "positive_depth_roots": 0, "kabsch_initializations": 0,
        "center_initializations": 0, "config": asdict(cfg)}
    for subset in __import__("itertools").combinations(range(len(vertices)), 4):
        corners = vertices[list(subset)]
        bearings = bearings_function(corners, K)
        diagnostics["quartets"] += 1
        for orbit_index, orbit in enumerate(orbits):
            system = unknown.build_assignment_system(corners, orbit.representative, K)
            diagnostics["algebraic_solves"] += 1
            try:
                root_groups = _solve_square_roots(
                    system, projective, bank, cfg.route_mode)
            except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError,
                    FloatingPointError):
                diagnostics["algebraic_failures"] += 1
                continue
            diagnostics["successful_square_routes"] += len(root_groups)
            square_roots = np.concatenate(root_groups)
            diagnostics["square_roots"] += len(square_roots)
            refs = unknown.refs_for_assignment(orbit.representative)
            for root_index, complex_root in enumerate(square_roots):
                relative_imag = float(np.max(np.abs(complex_root.imag)/
                                             (1.0+np.abs(complex_root.real))))
                if relative_imag > cfg.near_real_relative:
                    continue
                diagnostics["near_real_roots"] += 1
                root = complex_root.real
                if np.any(root[:4] <= 0.0) or not np.all(np.isfinite(root)):
                    continue
                diagnostics["positive_depth_roots"] += 1
                phi = math.degrees(math.atan2(float(root[5]), float(root[4])))
                object_points = unknown.quotient_corner_points(refs, phi)
                quotient_rvec, tvec, alignment = prototype._recover_pose(
                    object_points, root[:4, None]*bearings)
                if not np.all(np.isfinite(quotient_rvec)) or not np.all(np.isfinite(tvec)):
                    continue
                diagnostics["kabsch_initializations"] += 1
                for center_observation, center in enumerate(centers):
                    for center_identity in (2, 3, 4, 5):
                        try:
                            split = unknown.split_layer_angles_from_center(
                                center, center_identity, K, quotient_rvec, tvec, phi)
                        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                            continue
                        margin = 45.0+cfg.initial_angle_margin_deg
                        if (not np.isfinite(split.theta1_deg) or
                                not np.isfinite(split.theta2_deg) or
                                abs(split.theta1_deg) > margin or
                                abs(split.theta2_deg) > margin):
                            continue
                        theta1 = float(np.clip(split.theta1_deg, -45.0, 45.0))
                        theta2 = float(np.clip(split.theta2_deg, -45.0, 45.0))
                        q = _candidate_q(quotient_rvec, tvec, theta1, theta2)
                        pv, pc = project_state(q, K, geometry)
                        match = match_anonymous(
                            vertices, centers, pv, pc,
                            cfg.vertex_sigma_px, cfg.center_sigma_px,
                            delta=cfg.huber_delta, dummy_z=cfg.dummy_z,
                            deadzone_z=cfg.deadzone_z,
                            saturation_radius_px=cfg.saturation_radius_px,
                            correct_radius_px=cfg.correct_radius_px)
                        diagnostics["center_initializations"] += 1
                        initial.append({"q": q, "cost": match.cost_per_observation,
                            "projected_vertices": pv, "projected_centers": pc,
                            "match": match,
                            "source_key": (tuple(subset), orbit_index, root_index,
                                           center_observation, center_identity),
                            "alignment_rms": float(alignment),
                            "circle_residual": float(split.circle_residual),
                            "linear_residual": float(split.linear_residual)})
        # An all-observation zero robust cost is a certificate available from
        # the observations themselves. It restores the clean-mode fast exit
        # without looking at GT or point identities.
        exact_fit = any(max(
            item["match"].vertices.distances_px+item["match"].centers.distances_px,
            default=float("inf")) <= 1e-3 for item in initial)
        if exact_fit:
            diagnostics["stopped_on_exact_observation_fit"] = True
            break
    diagnostics.setdefault("stopped_on_exact_observation_fit", False)
    diagnostics["initial_generation_ms"] = 1000*(time.perf_counter()-start)
    selection_start = time.perf_counter()
    selected = _distinct(initial, cfg.initial_limit,
                         cfg.initial_geometry_separation_px)
    diagnostics["initial_raw_count"] = len(initial)
    diagnostics["initial_selected_count"] = len(selected)
    diagnostics["initial_selection_ms"] = 1000*(time.perf_counter()-selection_start)
    refined = []
    refine_started = time.perf_counter()
    for item in selected:
        if (item["match"].vertices.correct_count >= 4 and
                item["match"].centers.correct_count >= 1):
            refined.append({"q": item["q"], "cost": item["cost"],
                "projected_vertices": item["projected_vertices"],
                "projected_centers": item["projected_centers"],
                "source_key": item["source_key"], "match": item["match"],
                "outer_iterations": 0, "function_evaluations": 0,
                "jacobian_rank": None, "singular_values": (),
                "refined": False})
        result = refine_state(item["q"], vertices, centers, K, geometry,
            vertex_sigma=cfg.vertex_sigma_px, center_sigma=cfg.center_sigma_px,
            huber_delta=cfg.huber_delta, dummy_z=cfg.dummy_z,
            deadzone_z=cfg.deadzone_z,
            saturation_radius_px=cfg.saturation_radius_px,
            correct_radius_px=cfg.correct_radius_px,
            max_outer=cfg.max_outer, max_nfev=cfg.max_nfev)
        if not result.success:
            continue
        pv, pc = project_state(result.q, K, geometry)
        refined.append({"q": result.q, "cost": result.match.cost_per_observation,
            "projected_vertices": pv, "projected_centers": pc,
            "source_key": item["source_key"], "match": result.match,
            "outer_iterations": result.outer_iterations,
            "function_evaluations": result.function_evaluations,
            "jacobian_rank": result.jacobian_rank,
            "singular_values": result.singular_values, "refined": True})
    diagnostics["refinement_ms"] = 1000*(time.perf_counter()-refine_started)
    coverage_start = time.perf_counter()
    physically_valid = []
    invalid_geometry = []
    for index,item in enumerate(refined):
        try:
            item['_descriptor'] = facelet_descriptor(item['q'],K)
            physically_valid.append(item)
        except ValueError as error:
            invalid_geometry.append({'raw_refined_index':index,'reason':str(error)})
    diagnostics['raw_refined_count'] = len(refined)
    diagnostics['invalid_geometry_rejections'] = invalid_geometry
    refined = physically_valid
    bbox_error = None
    if detector_bbox is not None and cfg.bbox_weight:
        pending_evidence = []
        for item in refined:
            try:
                evidence = bbox_evidence(
                    item["q"], K, detector_bbox, box_format=cfg.bbox_format,
                    center_fraction=cfg.bbox_center_fraction,
                    min_center_px=cfg.bbox_min_center_px,
                    log_scale_sigma=cfg.bbox_log_scale_sigma,
                    huber_delta=cfg.huber_delta)
                pending_evidence.append(evidence)
            except (ValueError, FloatingPointError) as error:
                bbox_error = str(error)
                break
        if bbox_error is None:
            for item,evidence in zip(refined,pending_evidence):
                item["point_cost"] = item["cost"]
                item["bbox_evidence"] = evidence
                item["cost"] += float(cfg.bbox_weight)*evidence.cost
    # Point-score truncation alone can spend all 64 places on near-identical
    # anonymous explanations.  Preserve the best supported candidates, then
    # fill the reserved tail by farthest full-54-facelet geometry.  This uses
    # only a candidate's own pose and K; it is independent of GT/identity.
    point_sorted = (_distinct(refined, cfg.final_limit,
                             cfg.final_geometry_separation_px)
                    if cfg.record_selection_comparison or cfg.selection_strategy == "legacy_point_sort" else [])
    covered = select_covering_candidates(
        refined, K, limit=cfg.final_limit,
        score_slots=min(cfg.coverage_score_slots, cfg.final_limit),
        minimum_separation_px=cfg.final_geometry_separation_px
        ) if cfg.record_selection_comparison or cfg.selection_strategy == "cover" else []
    if cfg.selection_strategy == "legacy_point_sort":
        final = point_sorted
    elif cfg.selection_strategy == "cover":
        final = covered
    else:
        raise ValueError(f"unknown selection_strategy: {cfg.selection_strategy}")
    outputs = []
    for rank, item in enumerate(final, 1):
        q = item["q"]
        outputs.append({"rank": rank, "observation_cost": float(item["cost"]),
            "refined": bool(item["refined"]),
            "output": {"rvec": q[:3].reshape(3, 1).tolist(),
                       "tvec": q[3:6].reshape(3, 1).tolist(), "axis": "z",
                       "theta1_deg": float(np.degrees(q[6])),
                       "theta2_deg": float(np.degrees(q[7]))},
            "source": {"corner_subset": list(item["source_key"][0]),
                       "orbit_index": item["source_key"][1],
                       "root_index": item["source_key"][2],
                       "center_observation": item["source_key"][3],
                       "center_identity": item["source_key"][4]},
            "matching": {"vertex_indices": item["match"].vertices.predicted_indices,
                         "center_indices": item["match"].centers.predicted_indices,
                         "vertex_distances_px": item["match"].vertices.distances_px,
                         "center_distances_px": item["match"].centers.distances_px},
            "point_correctness": {"radius_px": cfg.correct_radius_px,
                "vertex_flags": item["match"].vertices.correct_flags,
                "center_flags": item["match"].centers.correct_flags,
                "vertex_correct_count": item["match"].vertices.correct_count,
                "center_correct_count": item["match"].centers.correct_count},
            "refinement": {"outer_iterations": item["outer_iterations"],
                           "function_evaluations": item["function_evaluations"],
                           "jacobian_rank": item["jacobian_rank"],
                           "singular_values": item["singular_values"]}})
        if item.get("bbox_evidence") is not None:
            outputs[-1]["bbox"] = {
                "cost": item["bbox_evidence"].cost,
                "predicted_xyxy": item["bbox_evidence"].xyxy,
                "normalized_residual": item["bbox_evidence"].normalized_residual,
            }
    diagnostics["coverage_and_serialization_ms"] = 1000*(time.perf_counter()-coverage_start)
    diagnostics["refined_count"] = len(refined)
    diagnostics["selection_strategy"] = cfg.selection_strategy
    diagnostics["preselection_pool_recorded"] = bool(cfg.record_preselection)
    if cfg.record_preselection:
        diagnostics["preselection_candidates"] = [
            _pool_record(item, index) for index, item in enumerate(refined)]
    if cfg.record_selection_comparison:
        pool_indices = {id(item): index for index, item in enumerate(refined)}
        diagnostics["selection_comparison"] = {
            "legacy_point_sort": [
                {**_pool_record(item, pool_indices[id(item)]), "rank": rank}
                for rank, item in enumerate(point_sorted, 1)],
            "cover": [
                {**_pool_record(item, pool_indices[id(item)]), "rank": rank}
                for rank, item in enumerate(covered, 1)],
        }
    diagnostics["bbox_used"] = detector_bbox is not None and bool(cfg.bbox_weight) and bbox_error is None
    diagnostics["bbox_error"] = bbox_error
    diagnostics["candidate_count"] = len(outputs)
    diagnostics["elapsed_ms"] = 1000*(time.perf_counter()-start)
    if not outputs:
        diagnostics["status"] = "NO_CANDIDATES"
    return outputs, diagnostics
