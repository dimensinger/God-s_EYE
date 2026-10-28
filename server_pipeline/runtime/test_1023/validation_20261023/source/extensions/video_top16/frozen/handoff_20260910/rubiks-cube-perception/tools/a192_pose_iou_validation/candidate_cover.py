"""Cached identity-free white-facelet boundary coverage (no GT inputs)."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from core.metrics.facelet_geometry import build_facelet_geometry


@dataclass
class MeshDescriptor:
    polygons: np.ndarray
    samples: np.ndarray
    tree: object


def facelet_descriptor(q, K):
    q = np.asarray(q, dtype=float).reshape(8)
    geometry = build_facelet_geometry(active_axis="z",
        positive_layer_angle_deg=float(np.degrees(q[6])),
        negative_layer_angle_deg=float(np.degrees(q[7])))
    R = cv2.Rodrigues(q[:3])[0]
    if np.any((geometry.corners_model.reshape(-1, 3) @ R.T + q[3:6])[:,2] <= 0):
        raise ValueError("white geometry crosses camera plane")
    polygons = cv2.projectPoints(geometry.corners_model.reshape(-1, 3),
                                q[:3], q[3:6], K, None)[0].reshape(54, 4, 2)
    samples = np.concatenate((polygons.reshape(-1,2), polygons.mean(axis=1),
                            ((polygons+np.roll(polygons,1,axis=1))/2).reshape(-1,2)))
    return MeshDescriptor(polygons, samples, cKDTree(samples))


def boundary_sample_distance(a, b):
    """Coverage proxy, not continuous-boundary/IoU certificate."""
    return float(max(a.tree.query(b.samples)[0].max(), b.tree.query(a.samples)[0].max()))


def polygon_match_distance(a, b):
    costs = np.full((54,54), np.inf)
    for reverse in (False, True):
        right = b.polygons[:, ::-1] if reverse else b.polygons
        for shift in range(4):
            d = np.linalg.norm(a.polygons[:,None]-np.roll(right,shift,axis=1)[None], axis=-1)
            costs = np.minimum(costs, d.max(axis=-1))
    rows, cols = linear_sum_assignment(costs)
    # A small result certifies this bijection; a large one may retain an extra
    # duplicate, safer than deleting a geometrically different state.
    return float(costs[rows,cols].max())


def facelet_geometry_distance(left, right, K):
    a, b = facelet_descriptor(left["q"],K), facelet_descriptor(right["q"],K)
    return max(boundary_sample_distance(a,b), polygon_match_distance(a,b))


def _score_key(item):
    match = item["match"]
    return (-(match.vertices.correct_count+match.centers.correct_count),
            float(item["cost"]), 0 if not item.get("refined") else 1, item["source_key"])


def select_covering_candidates(items, K, *, limit=64, score_slots=48,
                               minimum_separation_px=.5, support_slack=2):
    if limit <= 0 or not items:
        return []
    ordered = sorted(items, key=_score_key)
    descriptors = [item['_descriptor'] if '_descriptor' in item else
                   facelet_descriptor(item["q"], K) for item in ordered]
    selected = []
    nearest = np.full(len(ordered), np.inf)
    alive = np.ones(len(ordered), dtype=bool)
    max_support = -_score_key(ordered[0])[0]

    def append(index):
        selected.append(index)
        alive[index] = False
        for j in np.flatnonzero(alive):
            distance = boundary_sample_distance(descriptors[index], descriptors[j])
            nearest[j] = min(nearest[j], distance)
            if (distance <= minimum_separation_px and
                polygon_match_distance(descriptors[index],descriptors[j]) <= minimum_separation_px):
                alive[j] = False

    for i in range(len(ordered)):
        if len(selected) >= min(max(0,score_slots),limit):
            break
        if alive[i]:
            append(i)
    if not selected:
        append(0)
    while len(selected) < limit:
        eligible = [j for j in np.flatnonzero(alive)
                    if -_score_key(ordered[j])[0] >= max_support-support_slack]
        if not eligible:
            break
        append(max(eligible, key=lambda j: (nearest[j], -j)))
    return [ordered[j] for j in selected]
