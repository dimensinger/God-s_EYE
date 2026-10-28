"""已知/当前关联下的鲁棒八参数位姿联合精化。

该模块只负责精化已给出的对应关系。未知对应时的全根代数初始化仍由上游候选
生成器负责，不能用本模块替代。
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Protocol, Sequence

import numpy as np

from core.utils.cube_model import (
    BASE_POSITIONS,
    CENTERS_3D,
    CORNERS_3D_BASE,
    facelet_outward_normals_with_morphology,
    facelet_positions_with_morphology,
    get_dynamic_corners,
)

from .association import (
    AssociationConfig,
    AssociationResult,
    associate_keypoints,
    association_discrete_cost,
)
from .edge_observations import (
    BodyPoint,
    EdgeObservation,
    EdgeProjectionLinearization,
    body_point_and_angle_derivatives,
    body_points_and_angle_derivatives,
    validate_edge_observations,
)
from .hypotheses import PoseState
from .observations import (
    CORNER_MODEL_OFFSET,
    MODEL_KEYPOINT_COUNT,
    KeypointCandidate,
    ModelProjection,
    model_kind,
    model_local_index,
)


def _finite_array(value, shape, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).copy()
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape {shape}")
    return result


@dataclass(frozen=True)
class CameraModel:
    intrinsic_matrix: np.ndarray
    distortion_coefficients: np.ndarray | None = None

    def __post_init__(self):
        intrinsic = _finite_array(self.intrinsic_matrix, (3, 3), "intrinsic_matrix")
        if (abs(float(intrinsic[2, 0])) > 1e-12
                or abs(float(intrinsic[2, 1])) > 1e-12
                or abs(float(intrinsic[2, 2] - 1.0)) > 1e-12):
            raise ValueError("intrinsic_matrix must have final row [0, 0, 1]")
        if abs(float(np.linalg.det(intrinsic[:2, :2]))) <= 1e-15:
            raise ValueError("intrinsic_matrix focal block must be nonsingular")
        distortion = self.distortion_coefficients
        if distortion is None:
            distortion = np.empty(0, dtype=np.float64)
        else:
            distortion = np.asarray(distortion, dtype=np.float64).reshape(-1).copy()
            if distortion.size not in (0, 4, 5, 8):
                raise ValueError("distortion must contain 0, 4, 5, or 8 OpenCV coefficients")
            if not np.all(np.isfinite(distortion)):
                raise ValueError("distortion coefficients must be finite")
        intrinsic.setflags(write=False)
        distortion.setflags(write=False)
        object.__setattr__(self, "intrinsic_matrix", intrinsic)
        object.__setattr__(self, "distortion_coefficients", distortion)


@dataclass(frozen=True)
class ProjectionLinearization:
    model_id: int
    object_point: np.ndarray
    camera_point: np.ndarray
    predicted_full_px: np.ndarray
    residual_full_px: np.ndarray
    residual_jacobian: np.ndarray


@dataclass(frozen=True)
class RefinementConfig:
    huber_delta: float = 2.5
    max_iterations: int = 5
    max_edge_joint_iterations: int = 2
    max_damping_retries: int = 3
    initial_damping: float = 1e-3
    damping_increase: float = 10.0
    damping_decrease: float = 0.3
    rotation_scale_rad: float = math.radians(1.0)
    translation_scale: float = 0.03
    layer_angle_scale_rad: float = math.radians(1.0)
    theta_limit_rad: float = math.pi / 4.0
    min_depth: float = 1e-6
    gradient_tolerance: float = 1e-8
    scaled_step_tolerance: float = 1e-7
    relative_cost_tolerance: float = 1e-10

    def __post_init__(self):
        for name in (
                "huber_delta", "initial_damping", "damping_increase",
                "damping_decrease", "rotation_scale_rad", "translation_scale",
                "layer_angle_scale_rad", "theta_limit_rad", "min_depth",
                "gradient_tolerance", "scaled_step_tolerance",
                "relative_cost_tolerance"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if (self.max_iterations <= 0 or self.max_edge_joint_iterations <= 0
                or self.max_damping_retries <= 0):
            raise ValueError("iteration and retry limits must be positive")
        if self.damping_increase <= 1.0 or self.damping_decrease >= 1.0:
            raise ValueError("damping multipliers must increase above and decrease below one")

    @property
    def parameter_scales(self) -> np.ndarray:
        return np.array([
            self.rotation_scale_rad, self.rotation_scale_rad, self.rotation_scale_rad,
            self.translation_scale, self.translation_scale, self.translation_scale,
            self.layer_angle_scale_rad, self.layer_angle_scale_rad,
        ], dtype=np.float64)


class RefinementStatus(str, Enum):
    CONVERGED = "CONVERGED"
    MAX_ITERATIONS = "MAX_ITERATIONS"
    NO_ACCEPTED_STEP = "NO_ACCEPTED_STEP"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    INSUFFICIENT_MATCHES = "INSUFFICIENT_MATCHES"
    INVALID_INITIAL_STATE = "INVALID_INITIAL_STATE"
    NUMERICAL_FAILURE = "NUMERICAL_FAILURE"


@dataclass
class RefinementBudget:
    max_full_refinements: int = 2
    full_refinements_used: int = 0

    def __post_init__(self):
        if self.max_full_refinements < 0 or self.full_refinements_used < 0:
            raise ValueError("refinement budget counts must be nonnegative")
        if self.full_refinements_used > self.max_full_refinements:
            raise ValueError("used refinements exceed maximum")

    @property
    def remaining(self) -> int:
        return self.max_full_refinements - self.full_refinements_used

    def try_consume(self) -> bool:
        if self.remaining <= 0:
            return False
        self.full_refinements_used += 1
        return True


class RefinementCallBudget(Protocol):
    """统一帧预算和独立精化预算都实现的最小协议。"""

    def try_consume(self) -> bool:
        ...


@dataclass(frozen=True)
class RefinementResult:
    status: RefinementStatus
    state: PoseState
    initial_robust_cost: float
    final_robust_cost: float
    iterations: int
    linearization_count: int
    damping_attempts: int
    accepted_steps: int
    final_whitened_radii: tuple[float, ...]
    normal_rank: int
    uncalibrated_covariance_count: int
    message: str
    final_edge_whitened_absolute_residuals: tuple[float, ...] = ()
    edge_observation_count: int = 0
    uncalibrated_edge_variance_count: int = 0


@dataclass(frozen=True)
class ReassociationRefinementResult:
    selected: RefinementResult
    first: RefinementResult
    second: RefinementResult | None
    initial_association: AssociationResult
    reassociated: AssociationResult | None
    selected_stage: str
    association_changed: bool
    first_full_observation_cost: float
    second_full_observation_cost: float | None
    selection_reason: str


def _skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(vector, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_exp(delta) -> np.ndarray:
    delta = _finite_array(np.asarray(delta, dtype=np.float64), (3,), "rotation increment")
    angle = float(np.linalg.norm(delta))
    generator = _skew(delta)
    if angle < 1e-8:
        return np.eye(3) + generator + 0.5 * generator @ generator
    sine_factor = math.sin(angle) / angle
    cosine_factor = (1.0 - math.cos(angle)) / (angle * angle)
    return np.eye(3) + sine_factor * generator + cosine_factor * generator @ generator


def apply_pose_increment(state: PoseState, increment) -> PoseState:
    increment = _finite_array(np.asarray(increment, dtype=np.float64), (8,), "pose increment")
    return PoseState(
        rotation=so3_exp(increment[:3]) @ state.rotation,
        translation=state.translation + increment[3:6],
        theta_rad=state.theta_rad + increment[6:8],
        axis=state.axis,
        facelet_state_id=state.facelet_state_id,
    )


def _all_model_geometry(state: PoseState) -> tuple[np.ndarray, np.ndarray]:
    """每个状态只生成一次14点几何和层角导数。"""
    points = get_dynamic_corners(
        state.axis, math.degrees(state.theta_rad[0]), math.degrees(state.theta_rad[1])
    )
    all_points = np.vstack((CENTERS_3D, points))
    derivatives = np.zeros((MODEL_KEYPOINT_COUNT, 3, 2), dtype=np.float64)
    axis_index = {"x": 0, "y": 1, "z": 2}[state.axis]
    crossed = np.empty_like(points)
    if axis_index == 0:
        crossed[:, 0] = 0.0
        crossed[:, 1] = -points[:, 2]
        crossed[:, 2] = points[:, 1]
    elif axis_index == 1:
        crossed[:, 0] = points[:, 2]
        crossed[:, 1] = 0.0
        crossed[:, 2] = -points[:, 0]
    else:
        crossed[:, 0] = -points[:, 1]
        crossed[:, 1] = points[:, 0]
        crossed[:, 2] = 0.0
    positive = CORNERS_3D_BASE[:, axis_index] > 0.0
    corner_derivatives = derivatives[CORNER_MODEL_OFFSET:]
    corner_derivatives[positive, :, 0] = -crossed[positive]
    corner_derivatives[~positive, :, 1] = crossed[~positive]
    return all_points, derivatives


def model_point_and_angle_derivatives(state: PoseState, model_id: int
                                      ) -> tuple[np.ndarray, np.ndarray]:
    """返回模型点及其对两个层角（弧度）的解析导数。"""
    model_kind(model_id)
    points, derivatives = _all_model_geometry(state)
    return points[model_id].copy(), derivatives[model_id].copy()


def _project_camera_points(camera_points: np.ndarray, camera: CameraModel,
                           *, compute_jacobian: bool = True
                           ) -> tuple[np.ndarray, np.ndarray | None]:
    """批量投影相机点，并返回像素对相机XYZ的N×2×3雅可比。"""
    camera_points = np.asarray(camera_points, dtype=np.float64)
    if (camera_points.ndim != 2 or camera_points.shape[1] != 3
            or not np.all(np.isfinite(camera_points))):
        raise ValueError("camera_points must be a finite Nx3 matrix")
    x_camera = camera_points[:, 0]
    y_camera = camera_points[:, 1]
    z_camera = camera_points[:, 2]
    if np.any(z_camera <= 0.0):
        raise ValueError("point lies at or behind the camera")
    x = x_camera / z_camera
    y = y_camera / z_camera
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    coefficients = np.zeros(8)
    coefficients[:len(camera.distortion_coefficients)] = camera.distortion_coefficients
    k1, k2, p1, p2, k3, k4, k5, k6 = coefficients
    numerator = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    denominator = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    if np.any(np.abs(denominator) <= 1e-15):
        raise ValueError("distortion denominator is singular")
    radial = numerator / denominator
    distorted = np.column_stack((
        x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
        y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
    ))
    pixel = distorted @ camera.intrinsic_matrix[:2, :2].T + camera.intrinsic_matrix[:2, 2]
    if not compute_jacobian:
        return pixel, None

    numerator_prime = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4
    denominator_prime = k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4
    radial_prime = ((numerator_prime * denominator - numerator * denominator_prime)
                    / (denominator * denominator))
    count = len(camera_points)
    distortion_jacobian = np.empty((count, 2, 2), dtype=np.float64)
    shared_xy = 2.0 * x * y * radial_prime + 2.0 * p1 * x + 2.0 * p2 * y
    distortion_jacobian[:, 0, 0] = (
        radial + 2.0 * x * x * radial_prime + 2.0 * p1 * y + 6.0 * p2 * x
    )
    distortion_jacobian[:, 0, 1] = shared_xy
    distortion_jacobian[:, 1, 0] = shared_xy
    distortion_jacobian[:, 1, 1] = (
        radial + 2.0 * y * y * radial_prime + 6.0 * p1 * y + 2.0 * p2 * x
    )
    normalized_wrt_camera = np.zeros((count, 2, 3), dtype=np.float64)
    normalized_wrt_camera[:, 0, 0] = 1.0 / z_camera
    normalized_wrt_camera[:, 0, 2] = -x_camera / (z_camera * z_camera)
    normalized_wrt_camera[:, 1, 1] = 1.0 / z_camera
    normalized_wrt_camera[:, 1, 2] = -y_camera / (z_camera * z_camera)
    pixel_wrt_camera = np.einsum(
        "ij,njk,nkl->nil", camera.intrinsic_matrix[:2, :2],
        distortion_jacobian, normalized_wrt_camera,
    )
    return pixel, pixel_wrt_camera


def _project_camera_point(camera_point: np.ndarray, camera: CameraModel,
                          *, compute_jacobian: bool = True
                          ) -> tuple[np.ndarray, np.ndarray | None]:
    pixels, jacobians = _project_camera_points(
        np.asarray(camera_point, dtype=np.float64).reshape(1, 3), camera,
        compute_jacobian=compute_jacobian,
    )
    return pixels[0], None if jacobians is None else jacobians[0]


def linearize_observation(state: PoseState, model_id: int, observed_full_px,
                          camera: CameraModel) -> ProjectionLinearization:
    observed = _finite_array(np.asarray(observed_full_px, dtype=np.float64), (2,),
                             "observed_full_px")
    model_kind(model_id)
    points, derivatives = _all_model_geometry(state)
    object_point = points[model_id]
    angle_derivatives = derivatives[model_id]
    rotated_point = state.rotation @ object_point
    camera_point = rotated_point + state.translation
    predicted, projection_jacobian = _project_camera_point(camera_point, camera)
    residual = observed - predicted
    residual_jacobian = np.zeros((2, 8))
    residual_jacobian[:, :3] = projection_jacobian @ _skew(rotated_point)
    residual_jacobian[:, 3:6] = -projection_jacobian
    residual_jacobian[:, 6:8] = -projection_jacobian @ state.rotation @ angle_derivatives
    return ProjectionLinearization(
        model_id=int(model_id),
        object_point=object_point,
        camera_point=camera_point,
        predicted_full_px=predicted,
        residual_full_px=residual,
        residual_jacobian=residual_jacobian,
    )


def linearize_edge_observation(
        state: PoseState,
        observation: EdgeObservation,
        camera: CameraModel,
        ) -> EdgeProjectionLinearization:
    """Linearize one original-image edge-normal residual in all eight variables."""
    if not isinstance(observation, EdgeObservation):
        raise TypeError("observation must be an EdgeObservation")
    object_point, angle_derivatives = body_point_and_angle_derivatives(
        state, observation.body_point
    )
    rotated_point = state.rotation @ object_point
    camera_point = rotated_point + state.translation
    predicted, projection_jacobian = _project_camera_point(camera_point, camera)
    residual_2d = observation.observed_full_px - predicted
    residual_jacobian_2d = np.zeros((2, 8), dtype=np.float64)
    residual_jacobian_2d[:, :3] = projection_jacobian @ _skew(rotated_point)
    residual_jacobian_2d[:, 3:6] = -projection_jacobian
    residual_jacobian_2d[:, 6:8] = (
        -projection_jacobian @ state.rotation @ angle_derivatives
    )
    return EdgeProjectionLinearization(
        observation_id=observation.observation_id,
        object_point=object_point,
        camera_point=camera_point,
        predicted_full_px=predicted,
        residual_normal_px=float(observation.normal_full_px @ residual_2d),
        residual_jacobian=observation.normal_full_px @ residual_jacobian_2d,
    )


def project_body_point(state: PoseState, body_point: BodyPoint,
                       camera: CameraModel) -> np.ndarray:
    """Project a layer-aware material point to original-image pixels."""
    point, _ = body_point_and_angle_derivatives(state, body_point)
    projected, _ = _project_camera_point(
        state.rotation @ point + state.translation, camera, compute_jacobian=False
    )
    return projected


def project_body_points(state: PoseState, body_points,
                        camera: CameraModel) -> np.ndarray:
    """Batch-project layer-aware material points to original-image pixels."""
    points, _ = body_points_and_angle_derivatives(state, body_points)
    projected, _ = _project_camera_points(
        points @ state.rotation.T + state.translation, camera,
        compute_jacobian=False,
    )
    return projected


def project_model_point(state: PoseState, model_id: int, camera: CameraModel) -> np.ndarray:
    point, _ = model_point_and_angle_derivatives(state, model_id)
    projected, _ = _project_camera_point(state.rotation @ point + state.translation, camera,
                                         compute_jacobian=False)
    return projected


def project_state(state: PoseState, camera: CameraModel,
                  model_ids: Sequence[int] = tuple(range(MODEL_KEYPOINT_COUNT)),
                  prediction_covariance_px2=None) -> tuple[ModelProjection, ...]:
    points, _ = _all_model_geometry(state)
    ids = tuple(model_ids)
    for model_id in ids:
        model_kind(model_id)
    indices = np.asarray(ids, dtype=int)
    camera_points = points[indices] @ state.rotation.T + state.translation
    pixels, _ = _project_camera_points(camera_points, camera, compute_jacobian=False)
    return tuple(ModelProjection(
            model_id=model_id, xy_full_px=pixel, visible=True,
            prediction_covariance_px2=prediction_covariance_px2,
        ) for model_id, pixel in zip(ids, pixels))


_CORNER_ADJACENT_FACELETS = tuple(
    tuple(int(index) for index in np.flatnonzero(np.isclose(
        np.sum((BASE_POSITIONS - corner) ** 2, axis=1), 0.5,
        rtol=0.0, atol=1e-12,
    )))
    for corner in CORNERS_3D_BASE
)
if any(len(indices) != 3 for indices in _CORNER_ADJACENT_FACELETS):
    raise RuntimeError("each cube corner must have exactly three adjacent facelets")


def visible_model_keypoint_ids(state: PoseState, facing_epsilon: float = 1e-9
                               ) -> tuple[int, ...]:
    """Return centers and corners supported by current dynamic surface normals."""
    if not math.isfinite(facing_epsilon) or facing_epsilon < 0.0:
        raise ValueError("facing_epsilon must be finite and nonnegative")
    center_camera = CENTERS_3D @ state.rotation.T + state.translation
    normal_camera = (CENTERS_3D / 1.5) @ state.rotation.T
    facing = ((center_camera[:, 2] > 0.0)
              & (np.einsum("ij,ij->i", normal_camera, -center_camera)
                 > facing_epsilon))
    center_ids = np.flatnonzero(facing).tolist()
    theta_degrees = np.degrees(state.theta_rad)
    facelet_centers = facelet_positions_with_morphology(
        state.axis, float(theta_degrees[0]), float(theta_degrees[1])
    )
    facelet_normals = facelet_outward_normals_with_morphology(
        state.axis, float(theta_degrees[0]), float(theta_degrees[1])
    )
    facelet_centers_camera = facelet_centers @ state.rotation.T + state.translation
    facelet_normals_camera = facelet_normals @ state.rotation.T
    facelet_facing = (
        (facelet_centers_camera[:, 2] > 0.0)
        & (np.einsum("ij,ij->i", facelet_normals_camera, -facelet_centers_camera)
           > facing_epsilon)
    )
    dynamic_corners, _ = _all_model_geometry(state)
    corners_camera = dynamic_corners[CORNER_MODEL_OFFSET:] @ state.rotation.T \
        + state.translation
    corner_visible = np.array([
        corners_camera[index, 2] > 0.0
        and bool(np.any(facelet_facing[list(adjacent)]))
        for index, adjacent in enumerate(_CORNER_ADJACENT_FACELETS)
    ])
    corner_ids = (CORNER_MODEL_OFFSET + np.flatnonzero(corner_visible)).tolist()
    return tuple(int(model_id) for model_id in center_ids + corner_ids)


def _matched_candidates(candidates: Sequence[KeypointCandidate], association: AssociationResult
                        ) -> tuple[tuple[KeypointCandidate, int, np.ndarray], ...]:
    by_id: dict[int, KeypointCandidate] = {}
    for candidate in candidates:
        if candidate.candidate_id in by_id:
            raise ValueError("candidate_id values must be unique")
        by_id[candidate.candidate_id] = candidate
    result = []
    for match in association.matches:
        if match.candidate_id not in by_id:
            raise ValueError(f"association references missing candidate {match.candidate_id}")
        candidate = by_id[match.candidate_id]
        if candidate.kind is not model_kind(match.model_id):
            raise ValueError("association contains a cross-type match")
        if candidate.hard_identity is not None and candidate.hard_identity != match.model_id:
            raise ValueError("association violates a hard identity")
        cholesky = np.linalg.cholesky(candidate.covariance_full_px2)
        whitening = np.linalg.solve(cholesky, np.eye(2))
        result.append((candidate, match.model_id, whitening))
    return tuple(result)


def _linearize(state: PoseState, matched, camera: CameraModel, config: RefinementConfig,
               *, compute_jacobian: bool,
               edge_observations: Sequence[EdgeObservation] = (),
               ) -> tuple[
                   float, np.ndarray, np.ndarray, tuple[float, ...], tuple[float, ...]
               ]:
    points, derivatives = _all_model_geometry(state)
    model_ids = np.fromiter((model_id for _, model_id, _ in matched), dtype=np.int64)
    observed = np.stack([candidate.xy_full_px for candidate, _, _ in matched])
    whitening = np.stack([matrix for _, _, matrix in matched])
    object_points = points[model_ids]
    rotated_points = object_points @ state.rotation.T
    camera_points = rotated_points + state.translation
    predicted, projection_jacobians = _project_camera_points(
        camera_points, camera, compute_jacobian=compute_jacobian
    )
    whitened_residuals = np.einsum("nij,nj->ni", whitening, observed - predicted)
    radii = np.linalg.norm(whitened_residuals, axis=1)
    outside = radii > config.huber_delta
    weights = np.ones_like(radii)
    weights[outside] = config.huber_delta / radii[outside]
    square_root_weights = np.sqrt(weights)
    point_robust_terms = 0.5 * radii * radii
    point_robust_terms[outside] = config.huber_delta * (
        radii[outside] - 0.5 * config.huber_delta
    )
    point_residual = (square_root_weights[:, None] * whitened_residuals).reshape(-1)
    if compute_jacobian:
        count = len(model_ids)
        skew_rotated = np.zeros((count, 3, 3), dtype=np.float64)
        skew_rotated[:, 0, 1] = -rotated_points[:, 2]
        skew_rotated[:, 0, 2] = rotated_points[:, 1]
        skew_rotated[:, 1, 0] = rotated_points[:, 2]
        skew_rotated[:, 1, 2] = -rotated_points[:, 0]
        skew_rotated[:, 2, 0] = -rotated_points[:, 1]
        skew_rotated[:, 2, 1] = rotated_points[:, 0]
        residual_jacobians = np.empty((count, 2, 8), dtype=np.float64)
        residual_jacobians[:, :, :3] = np.einsum(
            "nij,njk->nik", projection_jacobians, skew_rotated
        )
        residual_jacobians[:, :, 3:6] = -projection_jacobians
        camera_angle_derivatives = np.einsum(
            "ij,njk->nik", state.rotation, derivatives[model_ids]
        )
        residual_jacobians[:, :, 6:8] = -np.einsum(
            "nij,njk->nik", projection_jacobians, camera_angle_derivatives
        )
        whitened_jacobians = np.einsum(
            "nij,njk->nik", whitening, residual_jacobians
        )
        point_jacobian = (
            square_root_weights[:, None, None] * whitened_jacobians
        ).reshape(-1, 8)
    else:
        point_jacobian = np.empty((0, 8), dtype=np.float64)

    if edge_observations:
        edge_points, edge_angle_derivatives = body_points_and_angle_derivatives(
            state, (observation.body_point for observation in edge_observations)
        )
        edge_rotated = edge_points @ state.rotation.T
        edge_camera_points = edge_rotated + state.translation
        edge_predicted, edge_projection_jacobians = _project_camera_points(
            edge_camera_points, camera, compute_jacobian=compute_jacobian
        )
        edge_observed = np.stack([
            observation.observed_full_px for observation in edge_observations
        ])
        edge_normals = np.stack([
            observation.normal_full_px for observation in edge_observations
        ])
        edge_inverse_sigma = 1.0 / np.sqrt(np.array([
            observation.variance_normal_px2 for observation in edge_observations
        ]))
        edge_residual_normal = np.einsum(
            "ni,ni->n", edge_normals, edge_observed - edge_predicted
        )
        edge_whitened = edge_residual_normal * edge_inverse_sigma
        edge_radii = np.abs(edge_whitened)
        edge_outside = edge_radii > config.huber_delta
        edge_weights = np.ones_like(edge_radii)
        edge_weights[edge_outside] = config.huber_delta / edge_radii[edge_outside]
        edge_square_root_weights = np.sqrt(edge_weights)
        edge_robust_terms = 0.5 * edge_radii * edge_radii
        edge_robust_terms[edge_outside] = config.huber_delta * (
            edge_radii[edge_outside] - 0.5 * config.huber_delta
        )
        edge_residual = edge_square_root_weights * edge_whitened
        if compute_jacobian:
            edge_count = len(edge_observations)
            edge_skew_rotated = np.zeros((edge_count, 3, 3), dtype=np.float64)
            edge_skew_rotated[:, 0, 1] = -edge_rotated[:, 2]
            edge_skew_rotated[:, 0, 2] = edge_rotated[:, 1]
            edge_skew_rotated[:, 1, 0] = edge_rotated[:, 2]
            edge_skew_rotated[:, 1, 2] = -edge_rotated[:, 0]
            edge_skew_rotated[:, 2, 0] = -edge_rotated[:, 1]
            edge_skew_rotated[:, 2, 1] = edge_rotated[:, 0]
            edge_residual_jacobians = np.empty((edge_count, 2, 8), dtype=np.float64)
            edge_residual_jacobians[:, :, :3] = np.einsum(
                "nij,njk->nik", edge_projection_jacobians, edge_skew_rotated
            )
            edge_residual_jacobians[:, :, 3:6] = -edge_projection_jacobians
            edge_camera_angle_derivatives = np.einsum(
                "ij,njk->nik", state.rotation, edge_angle_derivatives
            )
            edge_residual_jacobians[:, :, 6:8] = -np.einsum(
                "nij,njk->nik", edge_projection_jacobians,
                edge_camera_angle_derivatives,
            )
            edge_jacobian = np.einsum(
                "ni,nij->nj", edge_normals, edge_residual_jacobians
            ) * edge_inverse_sigma[:, None]
            edge_jacobian *= edge_square_root_weights[:, None]
        else:
            edge_jacobian = np.empty((0, 8), dtype=np.float64)
    else:
        edge_radii = np.empty(0, dtype=np.float64)
        edge_robust_terms = np.empty(0, dtype=np.float64)
        edge_residual = np.empty(0, dtype=np.float64)
        edge_jacobian = np.empty((0, 8), dtype=np.float64)

    residual = np.concatenate((point_residual, edge_residual))
    jacobian = np.vstack((point_jacobian, edge_jacobian)) if compute_jacobian \
        else np.empty((0, 8), dtype=np.float64)
    return (
        float(np.sum(point_robust_terms) + np.sum(edge_robust_terms)),
        residual,
        jacobian,
        tuple(radii.tolist()),
        tuple(edge_radii.tolist()),
    )


def _all_depths_valid(state: PoseState, matched, camera: CameraModel,
                      min_depth: float,
                      edge_observations: Sequence[EdgeObservation] = ()) -> bool:
    del camera
    points, _ = _all_model_geometry(state)
    for _, model_id, _ in matched:
        if float((state.rotation @ points[model_id] + state.translation)[2]) <= min_depth:
            return False
    if edge_observations:
        edge_points, _ = body_points_and_angle_derivatives(
            state, (observation.body_point for observation in edge_observations)
        )
        if np.any((edge_points @ state.rotation.T + state.translation)[:, 2] <= min_depth):
            return False
    return True


def _empty_result(status: RefinementStatus, state: PoseState, message: str,
                  uncalibrated_count: int = 0, *, edge_count: int = 0,
                  uncalibrated_edge_count: int = 0) -> RefinementResult:
    return RefinementResult(
        status=status, state=state, initial_robust_cost=math.inf,
        final_robust_cost=math.inf, iterations=0, linearization_count=0,
        damping_attempts=0, accepted_steps=0, final_whitened_radii=(),
        normal_rank=0, uncalibrated_covariance_count=uncalibrated_count,
        message=message,
        final_edge_whitened_absolute_residuals=(),
        edge_observation_count=edge_count,
        uncalibrated_edge_variance_count=uncalibrated_edge_count,
    )


def refine_pose_known_association(initial_state: PoseState,
                                  candidates: Sequence[KeypointCandidate],
                                  association: AssociationResult,
                                  camera: CameraModel,
                                  config: RefinementConfig = RefinementConfig(),
                                  budget: RefinementCallBudget | None = None,
                                  edge_observations: Sequence[EdgeObservation] = (),
                                  ) -> RefinementResult:
    """Refine points and optional trusted edges in one eight-variable call."""
    matched = _matched_candidates(candidates, association)
    edge_observations = validate_edge_observations(edge_observations)
    uncalibrated_count = sum(not candidate.covariance_calibrated
                             for candidate, _, _ in matched)
    uncalibrated_edge_count = sum(
        not observation.variance_calibrated for observation in edge_observations
    )
    edge_result_kwargs = {
        "edge_count": len(edge_observations),
        "uncalibrated_edge_count": uncalibrated_edge_count,
    }
    if budget is not None and not budget.try_consume():
        return _empty_result(RefinementStatus.BUDGET_EXHAUSTED, initial_state,
                             "full-refinement call budget exhausted", uncalibrated_count,
                             **edge_result_kwargs)
    if len(matched) < 4:
        return _empty_result(RefinementStatus.INSUFFICIENT_MATCHES, initial_state,
                             "at least four matched image points are required",
                             uncalibrated_count, **edge_result_kwargs)
    if (np.any(np.abs(initial_state.theta_rad) > config.theta_limit_rad)
            or not _all_depths_valid(initial_state, matched, camera, config.min_depth,
                                     edge_observations)):
        return _empty_result(RefinementStatus.INVALID_INITIAL_STATE, initial_state,
                             "initial layer angle or camera depth is invalid",
                             uncalibrated_count, **edge_result_kwargs)

    state = initial_state
    try:
        cost, residual, jacobian, radii, edge_radii = _linearize(
            state, matched, camera, config, compute_jacobian=True,
            edge_observations=edge_observations,
        )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        return _empty_result(RefinementStatus.NUMERICAL_FAILURE, initial_state,
                             f"initial linearization failed: {error}", uncalibrated_count,
                             **edge_result_kwargs)
    initial_cost = cost
    linearization_count = 1
    damping = config.initial_damping
    damping_attempts = 0
    accepted_steps = 0
    status = RefinementStatus.MAX_ITERATIONS
    message = "iteration limit reached"
    iterations = 0
    normal_rank = 0
    scales = config.parameter_scales

    iteration_limit = (min(config.max_iterations, config.max_edge_joint_iterations)
                       if edge_observations else config.max_iterations)
    for iteration in range(iteration_limit):
        iterations = iteration + 1
        scaled_jacobian = jacobian * scales[np.newaxis, :]
        normal = scaled_jacobian.T @ scaled_jacobian
        gradient = scaled_jacobian.T @ residual
        singular_values = np.linalg.svd(scaled_jacobian, compute_uv=False)
        if singular_values.size:
            tolerance = max(scaled_jacobian.shape) * np.finfo(float).eps * singular_values[0]
            normal_rank = int(np.count_nonzero(singular_values > tolerance))
        if float(np.linalg.norm(gradient, ord=np.inf)) <= config.gradient_tolerance:
            status = RefinementStatus.CONVERGED
            message = "scaled gradient tolerance reached"
            break

        accepted = False
        smallest_step = math.inf
        for _ in range(config.max_damping_retries):
            damping_attempts += 1
            try:
                scaled_increment = np.linalg.solve(normal + damping * np.eye(8), -gradient)
            except np.linalg.LinAlgError:
                damping *= config.damping_increase
                continue
            smallest_step = min(smallest_step, float(np.linalg.norm(scaled_increment)))
            trial = apply_pose_increment(state, scales * scaled_increment)
            if np.any(np.abs(trial.theta_rad) > config.theta_limit_rad):
                damping *= config.damping_increase
                continue
            try:
                (trial_cost, trial_residual, trial_jacobian,
                 trial_radii, trial_edge_radii) = _linearize(
                    trial, matched, camera, config, compute_jacobian=True,
                    edge_observations=edge_observations,
                )
                linearization_count += 1
            except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                damping *= config.damping_increase
                continue
            required_drop = config.relative_cost_tolerance * max(1.0, abs(cost))
            if trial_cost < cost - required_drop:
                relative_drop = (cost - trial_cost) / max(1.0, abs(cost))
                state = trial
                cost = trial_cost
                residual = trial_residual
                jacobian = trial_jacobian
                radii = trial_radii
                edge_radii = trial_edge_radii
                accepted_steps += 1
                damping = max(1e-15, damping * config.damping_decrease)
                accepted = True
                if (float(np.linalg.norm(scaled_increment)) <= config.scaled_step_tolerance
                        or relative_drop <= config.relative_cost_tolerance):
                    status = RefinementStatus.CONVERGED
                    message = "step or cost tolerance reached"
                break
            damping *= config.damping_increase

        if status is RefinementStatus.CONVERGED:
            break
        if not accepted:
            if (smallest_step <= config.scaled_step_tolerance
                    or (accepted_steps > 0 and cost < initial_cost)):
                status = RefinementStatus.CONVERGED
                message = "damped local minimum reached"
            else:
                status = RefinementStatus.NO_ACCEPTED_STEP
                message = "all damped trial steps were rejected"
            break

    return RefinementResult(
        status=status,
        state=state,
        initial_robust_cost=float(initial_cost),
        final_robust_cost=float(cost),
        iterations=iterations,
        linearization_count=linearization_count,
        damping_attempts=damping_attempts,
        accepted_steps=accepted_steps,
        final_whitened_radii=radii,
        normal_rank=normal_rank,
        uncalibrated_covariance_count=uncalibrated_count,
        message=message,
        final_edge_whitened_absolute_residuals=edge_radii,
        edge_observation_count=len(edge_observations),
        uncalibrated_edge_variance_count=uncalibrated_edge_count,
    )


def _full_observation_cost(result: RefinementResult,
                           candidates: Sequence[KeypointCandidate],
                           association: AssociationResult,
                           camera: CameraModel,
                           projections: Sequence[ModelProjection],
                           refinement_config: RefinementConfig,
                           association_config: AssociationConfig,
                           edge_observations: Sequence[EdgeObservation] = ()) -> float:
    if result.status in (
            RefinementStatus.BUDGET_EXHAUSTED,
            RefinementStatus.INSUFFICIENT_MATCHES,
            RefinementStatus.INVALID_INITIAL_STATE,
            RefinementStatus.NUMERICAL_FAILURE):
        return math.inf
    try:
        matched = _matched_candidates(candidates, association)
        robust_cost, _, _, _, _ = _linearize(
            result.state, matched, camera, refinement_config, compute_jacobian=False,
            edge_observations=edge_observations,
        )
        discrete_cost = association_discrete_cost(
            candidates, projections, association, association_config
        )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return math.inf
    return float(robust_cost + discrete_cost)


def refine_pose_with_single_reassociation(
        initial_state: PoseState,
        candidates: Sequence[KeypointCandidate],
        initial_association: AssociationResult,
        camera: CameraModel,
        *,
        budget: RefinementCallBudget,
        visible_model_ids: Sequence[int] = tuple(range(MODEL_KEYPOINT_COUNT)),
        refinement_config: RefinementConfig = RefinementConfig(),
        association_config: AssociationConfig = AssociationConfig(),
        reassociation_prediction_covariance_px2=None,
        edge_observations: Sequence[EdgeObservation] = (),
        minimum_normal_rank: int = 8,
        minimum_score_improvement: float = 1e-9,
        ) -> ReassociationRefinementResult:
    """最多执行“精化、一次重配、第二次精化”，并保留较好的完整评分。

    两次精化都通过同一个 ``budget.try_consume`` 入口预扣。重配没有改变对应时
    不浪费第二次精化；第二次秩下降、失败或完整观测成本未改善时返回第一次结果。
    """
    if not 0 <= minimum_normal_rank <= 8:
        raise ValueError("minimum_normal_rank must be in [0, 8]")
    if not math.isfinite(minimum_score_improvement) or minimum_score_improvement < 0.0:
        raise ValueError("minimum_score_improvement must be finite and nonnegative")
    visible_model_ids = tuple(int(model_id) for model_id in visible_model_ids)
    if len(visible_model_ids) != len(set(visible_model_ids)):
        raise ValueError("visible_model_ids must be unique")
    edge_observations = validate_edge_observations(edge_observations)

    first = refine_pose_known_association(
        initial_state, candidates, initial_association, camera,
        config=refinement_config, budget=budget,
        edge_observations=edge_observations,
    )
    first_projections = project_state(
        first.state, camera, visible_model_ids,
        prediction_covariance_px2=reassociation_prediction_covariance_px2,
    )
    first_cost = _full_observation_cost(
        first, candidates, initial_association, camera, first_projections,
        refinement_config, association_config, edge_observations,
    )
    if not math.isfinite(first_cost):
        return ReassociationRefinementResult(
            selected=first, first=first, second=None,
            initial_association=initial_association, reassociated=None,
            selected_stage="first", association_changed=False,
            first_full_observation_cost=first_cost,
            second_full_observation_cost=None,
            selection_reason="FIRST_REFINEMENT_NOT_SCORABLE",
        )

    reassociated = associate_keypoints(candidates, first_projections, association_config)
    first_pairs = initial_association.candidate_to_model
    second_pairs = reassociated.candidate_to_model
    association_changed = first_pairs != second_pairs
    if not association_changed:
        return ReassociationRefinementResult(
            selected=first, first=first, second=None,
            initial_association=initial_association, reassociated=reassociated,
            selected_stage="first", association_changed=False,
            first_full_observation_cost=first_cost,
            second_full_observation_cost=None,
            selection_reason="REASSOCIATION_UNCHANGED",
        )

    second = refine_pose_known_association(
        first.state, candidates, reassociated, camera,
        config=refinement_config, budget=budget,
        edge_observations=edge_observations,
    )
    second_projections = project_state(
        second.state, camera, visible_model_ids,
        prediction_covariance_px2=reassociation_prediction_covariance_px2,
    )
    second_cost = _full_observation_cost(
        second, candidates, reassociated, camera, second_projections,
        refinement_config, association_config, edge_observations,
    )
    if second.normal_rank < minimum_normal_rank or second.normal_rank < first.normal_rank:
        reason = "SECOND_REFINEMENT_OBSERVABILITY_WORSE"
        choose_second = False
    elif not math.isfinite(second_cost):
        reason = "SECOND_REFINEMENT_NOT_SCORABLE"
        choose_second = False
    elif second_cost + minimum_score_improvement < first_cost:
        reason = "SECOND_FULL_OBSERVATION_COST_IMPROVED"
        choose_second = True
    else:
        reason = "SECOND_FULL_OBSERVATION_COST_NOT_IMPROVED"
        choose_second = False
    return ReassociationRefinementResult(
        selected=second if choose_second else first,
        first=first, second=second,
        initial_association=initial_association, reassociated=reassociated,
        selected_stage="second" if choose_second else "first",
        association_changed=True,
        first_full_observation_cost=first_cost,
        second_full_observation_cost=second_cost,
        selection_reason=reason,
    )
