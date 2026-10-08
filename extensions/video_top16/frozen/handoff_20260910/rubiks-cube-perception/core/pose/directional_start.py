"""Bounded projection-only direction fallback for insufficient colored centers.

The 21 anchors and Halton quaternion construction are extracted from the local
geometry_pnp.enumerate_rvec_candidates. No old coarse_search/translation fitting
or hidden LM is invoked. Bbox scale and finite direction coverage are only
initialization heuristics; neither establishes a physical identity or accuracy.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from itertools import zip_longest
import math
import cv2
import numpy as np
from core.utils.cube_model import CORNERS_3D_BASE
from .association import AssociationConfig, associate_keypoints
from .cold_start import _diverse_coarse_states, _retain_diverse_grid, recover_from_colored_centers
from .hypotheses import PoseState
from .minimal_seed import image_bearings
from .proposals import propose_sparse_quartets
from .recovery import recover_from_quartets
from .refinement import project_state, visible_model_keypoint_ids


@dataclass(frozen=True)
class CubeSearchBox:
    xywh_full_px: tuple[float, float, float, float]
    timestamp_s: float
    source: str

    def __post_init__(self):
        box = tuple(float(x) for x in self.xywh_full_px)
        if len(box) != 4 or not all(math.isfinite(x) for x in box) or min(box[2:]) < 1:
            raise ValueError("finite original-image xywh box of at least one pixel required")
        if not math.isfinite(self.timestamp_s) or not isinstance(self.source, str) or not self.source:
            raise ValueError("current box needs finite timestamp and explicit source")
        object.__setattr__(self, "xywh_full_px", box)


@dataclass(frozen=True)
class DirectionalConfig:
    max_directions: int = 200
    top_directions: int = 8
    max_angle_states: int = 96
    retained_angle_states: int = 4
    max_quartets: int = 128
    beam_width: int = 64
    direction_stage_ms: float = 55.0
    angle_stage_ms: float = 30.0
    prediction_sigma_reference_px: float = 16.0

    def __post_init__(self):
        for name, cap in (("max_directions", 200), ("top_directions", 8),
                          ("max_angle_states", 200), ("retained_angle_states", 8),
                          ("max_quartets", 128), ("beam_width", 64)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= cap:
                raise ValueError(f"{name} must be an integer within 1..{cap}")
        for name in ("direction_stage_ms", "angle_stage_ms", "prediction_sigma_reference_px"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class DirectionalMode:
    direction_index: int
    rotation: np.ndarray
    translation: np.ndarray
    full_observation_cost: float


@dataclass(frozen=True)
class DirectionalReport:
    status: str
    directions_attempted: int
    directions_scored: int
    retained_directions: tuple[DirectionalMode, ...]
    angle_states_attempted: int
    angle_states_scored: int
    theta_pairs_deg: tuple
    stage_limit_reached: bool
    proposals: tuple
    recovery: object | None
    reason: str
    eligible_direction_count: int = 0
    directions_pruned: int = 0
    direction_cap_reached: bool = False
    retained_mode_indices: tuple = ()
    eligible_angle_states: int = 0
    angle_states_pruned: int = 0


def _halton(index, base):
    factor, value = 1.0, 0.0
    while index:
        factor /= base
        value += factor*(index % base)
        index //= base
    return value


@lru_cache(maxsize=8)
def direction_rotations(count=200):
    """Return a deterministic bounded, read-only set; not exhaustive SO(3)."""
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 200:
        raise ValueError("direction count must be an integer within 1..200")
    matrices = [np.eye(3)]
    for axis in range(3):
        for sign in (1, -1):
            v = np.zeros(3)
            v[axis] = sign*math.pi/2
            matrices.append(cv2.Rodrigues(v)[0])
    for sx in (1, -1):
        for sy in (1, -1):
            for sy2 in (0, 1):
                rx = cv2.Rodrigues(np.array([math.radians(sx*55), 0., 0.]))[0]
                ry = cv2.Rodrigues(np.array([0., math.radians(sy*30+sy2*180), 0.]))[0]
                matrices.append(rx @ ry)
    for axis in range(3):
        for sign in (1, -1):
            v = np.zeros(3)
            v[axis] = sign*math.pi/4
            matrices.append(cv2.Rodrigues(v)[0])
    for index in range(1, max(0, count-len(matrices))+1):
        u1, u2, u3 = (_halton(index, base) for base in (2, 3, 5))
        x, y = math.sqrt(1-u1)*math.sin(2*math.pi*u2), math.sqrt(1-u1)*math.cos(2*math.pi*u2)
        z, w = math.sqrt(u1)*math.sin(2*math.pi*u3), math.sqrt(u1)*math.cos(2*math.pi*u3)
        matrices.append(np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]))
    output = []
    for matrix in matrices[:count]:
        # Immutable bytes also prevent a caller from re-enabling write access
        # and poisoning this shared cached direction bank.
        output.append(np.frombuffer(np.asarray(matrix, dtype=np.float64).tobytes(), dtype=np.float64).reshape(3, 3))
    return tuple(output)


def _box_geometry(box, camera):
    x, y, w, h = box.xywh_full_px
    pixels = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h], [x+w/2, y+h/2]])
    rays = image_bearings(pixels, camera)
    normalized = rays[:, :2]/rays[:, 2:3]
    spans = np.ptp(normalized[:4], axis=0)
    if not np.all(np.isfinite(spans)) or np.min(spans) <= 1e-8:
        raise ValueError("bbox has degenerate undistorted angular extent")
    return normalized[4], spans


def _bbox_translation(rotation, normalized_center, spans):
    # Weak-perspective envelope at zero layer angle. This is an explicit
    # orientation-dependent bbox estimate, with no fitted point correspondence.
    rotated = CORNERS_3D_BASE @ rotation.T
    depth = math.sqrt(float(np.prod(np.ptp(rotated[:, :2], axis=0)/spans)))
    depth = max(depth, float(np.max(np.linalg.norm(CORNERS_3D_BASE, axis=1)))+1e-3)
    return np.r_[normalized_center*depth, depth]


def recover_from_directions(candidates, camera, box: CubeSearchBox, *, budget,
                            axes=("x", "y", "z"), facelet_state_id="unknown",
                            config=DirectionalConfig(), native=True):
    """Try bounded directions then a layer grid with the caller's frame budget.

    No GT or prior pose is accepted. A proposal's center identities come from
    current one-to-one soft matching and remain hypotheses. Without usable
    off-axis centers the current seed bridge honestly returns quotient roots.
    """
    candidates, axes = tuple(candidates), tuple(axes)
    if not axes or len(set(axes)) != len(axes) or any(a not in ("x", "y", "z") for a in axes):
        raise ValueError("one to three distinct axes required")
    if len({c.candidate_id for c in candidates}) != len(candidates):
        raise ValueError("unique observation IDs required")
    if (sum(c.kind.value == "corner" for c in candidates) > 24
            or sum(c.kind.value == "center" for c in candidates) > 16):
        raise ValueError("candidate overflow requires upstream spatial coverage; no silent truncation")
    if any(abs(c.timestamp_s-box.timestamp_s) > 1e-9 for c in candidates):
        raise ValueError("search box and observations must refer to the same current image")
    if sum(c.kind.value == "corner" for c in candidates) < 4 or budget.deadline_exceeded:
        return DirectionalReport("BUDGET_EXHAUSTED" if budget.deadline_exceeded else "INSUFFICIENT_CORNERS",
                                 0, 0, (), 0, 0, (), False, (), None, "No eligible four-corner search")
    start = budget.clock()
    center, spans = _box_geometry(box, camera)
    rotations = direction_rotations(config.max_directions)
    covariance = np.eye(2)*config.prediction_sigma_reference_px**2
    association_config = AssociationConfig(mahalanobis_gate_sq=36.0)
    modes, attempted, scored, limited, eligible_directions = [], 0, 0, False, 0
    for index, rotation in enumerate(rotations):
        if budget.deadline_exceeded or (budget.clock()-start)*1000 >= config.direction_stage_ms:
            limited = True
            break
        attempted += 1  # Failed projections consume the same finite work budget.
        translation = _bbox_translation(rotation, center, spans)
        state = PoseState(rotation, translation, [0., 0.], axes[0], facelet_state_id)
        try:
            projections = project_state(state, camera, visible_model_keypoint_ids(state), prediction_covariance_px2=covariance)
            association = associate_keypoints(candidates, projections, association_config)
        except (ValueError, np.linalg.LinAlgError):
            continue
        scored += 1
        if sum(m.model_id >= 6 for m in association.matches) < 4:
            continue
        eligible_directions += 1
        modes.append(DirectionalMode(index, rotation, translation, association.total_cost))
        modes.sort(key=lambda mode: (mode.full_observation_cost, mode.direction_index))
        modes = modes[:config.top_directions]
    budget.record_stage("cold_direction_projection_ms", start)
    start = budget.clock()
    eligible, angle_attempted, angle_scored, theta_pairs = [], 0, 0, set()
    for mode_index, state in _diverse_coarse_states(modes, axes, facelet_state_id, budget):
        if (budget.deadline_exceeded or (budget.clock()-start)*1000 >= config.angle_stage_ms
                or angle_attempted >= config.max_angle_states):
            limited = True
            break
        angle_attempted += 1
        theta_pairs.add(tuple(float(v) for v in np.degrees(state.theta_rad)))
        try:
            projections = project_state(state, camera, visible_model_keypoint_ids(state), prediction_covariance_px2=covariance)
            association = associate_keypoints(candidates, projections, association_config)
        except (ValueError, np.linalg.LinAlgError):
            continue
        angle_scored += 1
        if sum(m.model_id >= 6 for m in association.matches) < 4:
            continue
        center_pairs = tuple(sorted((m.candidate_id, m.model_id) for m in association.matches if m.model_id < 6))
        eligible.append((association.total_cost, angle_attempted, state, projections, center_pairs, mode_index))
    retained = _retain_diverse_grid(eligible, config.retained_angle_states)
    budget.record_stage("cold_direction_layer_grid_ms", start)
    start = budget.clock()
    per_state = []
    for _, _, state, projections, center_pairs, _ in retained:
        if budget.deadline_exceeded:
            break
        report = propose_sparse_quartets(candidates, projections, camera, axis=state.axis, budget=budget,
            center_pairs=center_pairs, beam_width=config.beam_width, association_config=association_config)
        per_state.append(report.proposals)
    proposals, seen = [], set()
    for row in zip_longest(*per_state):
        if budget.deadline_exceeded:
            break
        for proposal in row:
            if proposal is None or proposal.key in seen:
                continue
            seen.add(proposal.key)
            proposals.append(proposal)
            if len(proposals) >= config.max_quartets:
                break
        if len(proposals) >= config.max_quartets:
            break
    budget.record_stage("cold_direction_sparse_quartets_ms", start)
    recovery = recover_from_quartets(candidates, proposals, camera, budget=budget,
        facelet_state_id=facelet_state_id, native=native)
    return DirectionalReport(recovery.status, attempted, scored, tuple(modes), angle_attempted, angle_scored,
        tuple(sorted(theta_pairs)), limited, tuple(proposals), recovery,
        "Finite direction and bbox heuristic; no complete identity coverage or calibrated tracker acceptance.",
        eligible_directions, eligible_directions-len(modes), attempted == config.max_directions,
        tuple(sorted({modes[row[5]].direction_index for row in retained})), len(eligible), len(eligible)-len(retained))


@dataclass(frozen=True)
class ColdRecoveryReport:
    status: str
    branch: str
    colored: object
    directional: DirectionalReport | None


def recover_cold_start(candidates, camera, *, budget, box=None, axes=("x", "y", "z"),
                       facelet_state_id="unknown", directional_config=DirectionalConfig(), native=True):
    """Prefer current colored centers; use explicit current bbox for fallback."""
    candidates, axes = tuple(candidates), tuple(axes)
    colored = recover_from_colored_centers(candidates, camera, budget=budget, axes=axes,
                                         facelet_state_id=facelet_state_id, native=native)
    if colored.status != "NEEDS_DIRECTIONAL_OR_TEMPORAL_INITIALIZER" or box is None:
        return ColdRecoveryReport(colored.status, "COLORED_CENTERS", colored, None)
    directional = recover_from_directions(candidates, camera, box, budget=budget, axes=axes,
        facelet_state_id=facelet_state_id, config=directional_config, native=native)
    return ColdRecoveryReport(directional.status, "DIRECTIONAL_BBOX", colored, directional)
