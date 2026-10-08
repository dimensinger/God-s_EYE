"""Experimental, GT-free center-sticker four-side refinement in original pixels.

This is a pixel-domain approximation: without real camera intrinsics it does
not correct lens distortion. A semantic center proposal is required; finding a
colored quadrilateral alone never establishes cube-face or physical identity.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
from time import perf_counter

import cv2
import numpy as np


@dataclass(frozen=True)
class CenterQuadConfig:
    name: str = "color_region_joint4_cap5"
    minimum_center_confidence: float = .5
    minimum_locator_confidence: float = .5
    max_centers_per_frame: int = 4
    max_shift_px: float = 5.0
    crop_radius_roi_fraction: float = .24
    max_crop_radius_px: int = 160
    minimum_crop_radius_px: int = 16
    color_tolerance: int = 24
    polygon_epsilon_fraction: float = .035
    minimum_region_area_px: float = 64.0
    max_region_area_roi_fraction: float = .15
    min_side_length_px: float = 6.0
    search_half_width_px: int = 4
    samples_per_side: int = 9
    minimum_side_contrast: float = 12.0
    max_line_residual_px: float = 1.5
    ambiguity_score_fraction: float = .08
    ambiguity_center_separation_px: float = 1.0


CONFIG = CenterQuadConfig()


def line_intersection(a, b):
    """Intersection of homogeneous lines, or None for degenerate geometry."""
    cross = np.cross(np.asarray(a, float), np.asarray(b, float))
    if not np.isfinite(cross).all() or abs(cross[2]) < 1e-9:
        return None
    return cross[:2] / cross[2]


def diagonal_center(quad):
    q = np.asarray(quad, float).reshape(4, 2)
    h = np.column_stack((q, np.ones(4)))
    return line_intersection(np.cross(h[0], h[2]), np.cross(h[1], h[3]))


def _line(point, direction):
    normal = np.array([-direction[1], direction[0]], float)
    normal /= np.linalg.norm(normal)
    return np.r_[normal, -normal @ point]


def _sample(image, xy):
    points = np.asarray(xy, np.float32)
    return cv2.remap(image, points[..., 0], points[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).astype(np.float32)


def _project_midpoint(midpoint, fitted_point, fitted_normal):
    """Orthogonal projection onto a fitted line, with its unit normal."""
    return midpoint + fitted_normal * ((fitted_point - midpoint) @ fitted_normal)


def _side_candidates(image, contour, a, b, center, config):
    """At most two coherent whole-line candidates; no combinatorial pixel peaks."""
    direction = b - a
    length = float(np.linalg.norm(direction))
    if length < config.min_side_length_px:
        return []
    tangent = direction / length
    normal = np.array([-tangent[1], tangent[0]])
    if normal @ ((a + b) / 2 - center) < 0:
        normal = -normal
    t = (contour - a) @ tangent / length
    distance = (contour - a) @ normal
    segment = contour[(t > .2) & (t < .8) & (np.abs(distance) < .12 * length + 2)]
    if len(segment) < 4:
        return []
    vx, vy, x0, y0 = cv2.fitLine(segment.astype(np.float32), cv2.DIST_L2, 0, .01, .01).ravel()
    fitted_tangent = np.array([vx, vy], float)
    if abs(fitted_tangent @ tangent) < .94:
        return []
    if fitted_tangent @ tangent < 0:
        fitted_tangent = -fitted_tangent
    fitted_normal = np.array([-fitted_tangent[1], fitted_tangent[0]])
    if fitted_normal @ normal < 0:
        fitted_normal = -fitted_normal
    mid = _project_midpoint((a + b) / 2, np.array([x0, y0]), fitted_normal)
    sample_t = np.linspace(-.3, .3, config.samples_per_side) * length
    samples = mid + sample_t[:, None] * fitted_tangent
    offsets = np.arange(-config.search_half_width_px, config.search_half_width_px + 1, dtype=float)
    locations = samples[:, None] + offsets[None, :, None] * fitted_normal
    contrast = np.linalg.norm(_sample(image, locations + 1.5 * fitted_normal)
                              - _sample(image, locations - 1.5 * fitted_normal), axis=2)
    strengths = np.median(contrast, axis=0)
    peaks = [i for i in range(len(offsets))
             if strengths[i] >= config.minimum_side_contrast
             and (i == 0 or strengths[i] >= strengths[i - 1])
             and (i == len(offsets) - 1 or strengths[i] > strengths[i + 1])]
    peaks.sort(key=lambda i: (-float(strengths[i]), abs(float(offsets[i])), i))
    chosen = []
    for peak in peaks:
        if any(abs(peak - previous) < 2 for previous in chosen):
            continue
        chosen.append(peak)
        if len(chosen) == 2:
            break
    output = []
    for peak in chosen:
        low, high = max(0, peak - 1), min(len(offsets), peak + 2)
        indices = low + np.argmax(contrast[:, low:high], axis=1)
        positions = locations[np.arange(len(samples)), indices]
        vx, vy, x0, y0 = cv2.fitLine(positions.astype(np.float32), cv2.DIST_L2, 0, .01, .01).ravel()
        direction = np.array([vx, vy], float)
        if abs(direction @ fitted_tangent) < .94:
            continue
        line = _line(np.array([x0, y0]), direction)
        residual = float(np.percentile(np.abs(positions @ line[:2] + line[2]), 80))
        if residual > config.max_line_residual_px:
            continue
        output.append({"line": line, "strength": float(strengths[peak]), "residual": residual})
    return output


def _select_joint(sides, center, config):
    """Enumerate at most 2**4 line combinations with convexity and ambiguity checks."""
    if len(sides) != 4 or any(not s or len(s) > 2 for s in sides):
        return None, {"status": "missing_supported_sides", "combinations_evaluated": 0}
    solutions = []
    combinations = 0
    for combination in product(*sides):
        combinations += 1
        vertices = [line_intersection(combination[i - 1]["line"], combination[i]["line"]) for i in range(4)]
        if any(v is None for v in vertices):
            continue
        quad = np.asarray(vertices, float)
        polygon = quad.astype(np.float32)
        if not cv2.isContourConvex(polygon) or cv2.pointPolygonTest(polygon, tuple(map(float, center)), False) < 0:
            continue
        if np.min(np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)) < config.min_side_length_px:
            continue
        proposed = diagonal_center(quad)
        if proposed is None or np.linalg.norm(proposed - center) > config.max_shift_px:
            continue
        strength = float(np.mean([s["strength"] for s in combination]))
        score = strength - 2 * float(np.mean([s["residual"] for s in combination]))
        solutions.append((score, proposed, quad))
    audit = {"combinations_evaluated": combinations, "valid_quad_count": len(solutions)}
    if not solutions:
        return None, {**audit, "status": "joint_geometry_or_shift_rejected"}
    solutions.sort(key=lambda s: -s[0])
    best_score, best_center, best_quad = solutions[0]
    for alternative_score, alternative_center, _ in solutions[1:]:
        if (best_score - alternative_score <= config.ambiguity_score_fraction * max(best_score, 1)
                and np.linalg.norm(best_center - alternative_center) > config.ambiguity_center_separation_px):
            return None, {**audit, "status": "ambiguous_quad"}
    return best_center, {**audit, "status": "accepted", "quad_local": best_quad.tolist(), "joint_score": best_score}


def _refine_center(image, point, roi, other_centers, config):
    center = np.asarray(point["xy_full"], float)
    box = np.asarray(roi["xyxy"], float)
    if (not np.isfinite(center).all() or box.shape != (4,) or not np.isfinite(box).all()
            or box[2] <= box[0] or box[3] <= box[1]
            or np.any(center < box[:2]) or np.any(center > box[2:])):
        return None, {"status": "invalid_roi_or_outside"}
    scale = float(max(box[2:] - box[:2]))
    radius = int(np.clip(np.ceil(config.crop_radius_roi_fraction * scale),
                         config.minimum_crop_radius_px, config.max_crop_radius_px))
    height, width = image.shape[:2]
    left = max(0, int(np.floor(center[0])) - radius)
    top = max(0, int(np.floor(center[1])) - radius)
    right = min(width, int(np.floor(center[0])) + radius + 1)
    bottom = min(height, int(np.floor(center[1])) + radius + 1)
    if right <= left or bottom <= top:
        return None, {"status": "empty_patch"}
    origin = np.array([left, top], float)
    local_center = center - origin
    patch = image[top:bottom, left:right]
    seed = tuple(map(int, np.rint(local_center)))
    if not (0 <= seed[0] < patch.shape[1] and 0 <= seed[1] < patch.shape[0]):
        return None, {"status": "seed_outside"}
    flood_mask = np.zeros((patch.shape[0] + 2, patch.shape[1] + 2), np.uint8)
    tolerance = (config.color_tolerance,) * 3
    area, _, flood_mask, _ = cv2.floodFill(patch, flood_mask, seed, (0, 0, 0), tolerance, tolerance,
        flags=4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8))
    mask = flood_mask[1:-1, 1:-1]
    if area < config.minimum_region_area_px or area > config.max_region_area_roi_fraction * scale ** 2:
        return None, {"status": "region_scale_rejected"}
    if np.any(mask[0]) or np.any(mask[-1]) or np.any(mask[:, 0]) or np.any(mask[:, -1]):
        return None, {"status": "region_not_closed_in_patch"}
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(contours) != 1:
        return None, {"status": "ambiguous_color_region"}
    contour = contours[0]
    hull = cv2.convexHull(contour)
    polygon = cv2.approxPolyDP(hull, config.polygon_epsilon_fraction * cv2.arcLength(hull, True), True)
    if len(polygon) != 4 or not cv2.isContourConvex(polygon):
        return None, {"status": "region_not_quadrilateral"}
    if cv2.contourArea(contour) / max(cv2.contourArea(hull), 1) < .8:
        return None, {"status": "region_occluded_or_nonconvex"}
    quad = polygon.reshape(4, 2).astype(float)
    for other in other_centers:
        if np.linalg.norm(other - center) > 1 and cv2.pointPolygonTest(quad.astype(np.float32), tuple(map(float, other - origin)), False) >= 0:
            return None, {"status": "multiple_semantic_centers_in_region"}
    sides = [_side_candidates(patch, contour.reshape(-1, 2).astype(float),
                              quad[i], quad[(i + 1) % 4], local_center, config) for i in range(4)]
    proposed, audit = _select_joint(sides, local_center, config)
    audit.update({"region_area_px": area, "roi_scale_px": scale, "patch_origin": origin.tolist(),
                  "side_candidate_counts": [len(s) for s in sides]})
    if proposed is None:
        return None, audit
    audit["quad_original_px"] = (np.asarray(audit.pop("quad_local")) + origin).tolist()
    return proposed + origin, audit


def refine_center_quads(image_bgr, candidates, predicted_rois, config=CONFIG):
    """Return every input candidate in order; only accepted center coordinates move.

    Online inputs explicitly exclude GT, IDs of frames/physical stickers, masks,
    camera assumptions, and pose. Candidate crop_id joins the frozen locator.
    The center work cap falls back on overflow; it never drops a detection.
    """
    started = perf_counter()
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("expected original BGR uint8 image")
    if config.max_centers_per_frame < 1 or not 0 < config.max_shift_px <= 5:
        raise ValueError("invalid bounded refinement configuration")
    roi_by_id = {r["crop_id"]: r for r in predicted_rois}
    if len(roi_by_id) != len(predicted_rois):
        raise ValueError("duplicate predicted ROI crop_id")
    eligible = [i for i, p in enumerate(candidates) if p["kind"] == "center"
                and p["confidence"] >= config.minimum_center_confidence]
    eligible.sort(key=lambda i: (-candidates[i]["confidence"], i))
    selected = set(eligible[:config.max_centers_per_frame])
    all_centers = [np.asarray(p["xy_full"], float) for p in candidates if p["kind"] == "center"
                   and p["confidence"] >= config.minimum_center_confidence]
    output, counts = [], Counter()
    for index, point in enumerate(candidates):
        proposed = None
        if point["kind"] != "center":
            audit = {"status": "not_center"}
        elif point["confidence"] < config.minimum_center_confidence:
            audit = {"status": "weak_semantic_center"}
        elif index not in selected:
            audit = {"status": "center_work_cap"}
        else:
            roi = roi_by_id.get(point.get("crop_id"))
            if roi is None or roi["confidence"] < config.minimum_locator_confidence:
                audit = {"status": "missing_or_weak_locator"}
            else:
                proposed, audit = _refine_center(image_bgr, point, roi, all_centers, config)
        accepted = proposed is not None
        new = {**point, "xy_full": proposed.tolist() if accepted else list(point["xy_full"])}
        new["center_quad_refinement"] = {**audit, "accepted": accepted,
            "applied_shift_px": float(np.linalg.norm(proposed - point["xy_full"])) if accepted else 0.0}
        counts[audit["status"]] += 1
        output.append(new)
    return output, {"configuration": asdict(config), "status_counts": dict(counts),
                    "candidate_count": len(candidates), "coordinate_domain": "uncalibrated_original_pixels",
                    "max_combinations_per_center": 16, "GT_used_online": False,
                    "incremental_ms": (perf_counter() - started) * 1000}
