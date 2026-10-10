"""Strict per-physical-facelet IoU evaluation.

The evaluator deliberately consumes *GT* geometry and physical-ID keyed regions.
It never consumes a predicted viewing angle when constructing the grazing set.  A
renderer remains responsible for depth visibility and physical-ID permutation;
this module applies the externally supplied occluder, freezes the GT sets, and
scores pose and end-to-end regions without clipping predictions to the GT cube.

Raster masks provide exact pixel-area measurements.  ``IoUBounds`` and
``classify_iou_bounds`` expose the same strict decision rule to a future
sub-pixel polygon/integration backend: only a lower bound above 0.75 passes, an
upper bound at or below 0.75 fails, and a straddling interval is indeterminate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


METRIC_VERSION = "facelet_iou_grazing80_v2"
IOU_THRESHOLD = 0.75
GRAZING_ANGLE_DEG = 80.0
_VALID_FACELET_IDS = frozenset(range(54))

VectorTable = Union[Mapping[int, Sequence[float]], np.ndarray]
MaskTable = Mapping[int, np.ndarray]


class FrameStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNSCORABLE_NO_VISIBLE_GT = "UNSCORABLE_NO_VISIBLE_GT"
    UNSCORABLE_NO_EVALUABLE_GT = "UNSCORABLE_NO_EVALUABLE_GT"
    GT_UNCERTAIN = "GT_UNCERTAIN"
    METRIC_INDETERMINATE = "METRIC_INDETERMINATE"


class IdentityStatus(str, Enum):
    CORRECT = "CORRECT"
    INCORRECT = "INCORRECT"
    UNKNOWN = "UNKNOWN"
    MISSING = "MISSING"


class MetricDecision(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    INDETERMINATE = "INDETERMINATE"
    EXEMPT = "EXEMPT"


@dataclass(frozen=True)
class IoUBounds:
    """Closed, conservative bounds on an IoU value."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            raise ValueError("IoU bounds must be finite")
        if self.lower < 0.0 or self.upper > 1.0 or self.lower > self.upper:
            raise ValueError("IoU bounds must satisfy 0 <= lower <= upper <= 1")

    @classmethod
    def exact(cls, value: float) -> "IoUBounds":
        value = float(value)
        return cls(value, value)


def classify_iou_bounds(bounds: IoUBounds) -> MetricDecision:
    """Apply the frozen strict threshold to conservative IoU bounds."""

    if bounds.lower > IOU_THRESHOLD:
        return MetricDecision.PASS
    if bounds.upper <= IOU_THRESHOLD:
        return MetricDecision.FAIL
    return MetricDecision.INDETERMINATE


@dataclass(frozen=True)
class FaceletEvaluation:
    physical_id: int
    gt_view_angle_deg: float
    grazing_exempt: bool
    exclusion_reason: Optional[str]
    identity_status: IdentityStatus
    gt_area: int
    pose_pred_area: Optional[int]
    pose_intersection_area: Optional[int]
    pose_union_area: Optional[int]
    pose_iou: Optional[float]
    pose_decision: MetricDecision
    output_pred_area: Optional[int]
    output_intersection_area: Optional[int]
    output_union_area: Optional[int]
    output_iou: Optional[float]
    output_decision: MetricDecision
    area_precision_status: str
    diagnostic_reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["identity_status"] = self.identity_status.value
        result["pose_decision"] = self.pose_decision.value
        result["output_decision"] = self.output_decision.value
        result["diagnostic_reasons"] = list(self.diagnostic_reasons)
        return result


@dataclass(frozen=True)
class FrameEvaluation:
    metric_version: str
    frame_id: Optional[str]
    status: FrameStatus
    identity_correct_eval: bool
    gt_visible_ids: Tuple[int, ...]
    gt_eval_ids: Tuple[int, ...]
    gt_grazing_ids: Tuple[int, ...]
    gt_view_angle_deg_by_id: Mapping[int, float]
    exclusion_reason_by_id: Mapping[int, str]
    facelets: Mapping[int, FaceletEvaluation]
    min_pose_iou_eval: Optional[float]
    min_output_iou_eval: Optional[float]
    worst_eval_facelet_id: Optional[int]
    failed_eval_facelet_ids: Tuple[int, ...]
    indeterminate_eval_facelet_ids: Tuple[int, ...]
    extra_visible_ids: Tuple[int, ...]
    extra_pose_area: int
    extra_output_area: int
    invalid_extra_ids: Tuple[int, ...]
    pose_pass: bool
    output_pass: bool
    system_pass: bool
    failure_reason: Tuple[str, ...]
    gt_annotation_status: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_version": self.metric_version,
            "frame_id": self.frame_id,
            "status": self.status.value,
            "identity_correct_eval": self.identity_correct_eval,
            "gt_visible_ids": list(self.gt_visible_ids),
            "gt_eval_ids": list(self.gt_eval_ids),
            "gt_grazing_ids": list(self.gt_grazing_ids),
            "gt_view_angle_deg_by_id": {
                str(k): v for k, v in self.gt_view_angle_deg_by_id.items()
            },
            "exclusion_reason_by_id": {
                str(k): v for k, v in self.exclusion_reason_by_id.items()
            },
            "facelets": {str(k): v.to_dict() for k, v in self.facelets.items()},
            "min_pose_iou_eval": self.min_pose_iou_eval,
            "min_output_iou_eval": self.min_output_iou_eval,
            "worst_eval_facelet_id": self.worst_eval_facelet_id,
            "failed_eval_facelet_ids": list(self.failed_eval_facelet_ids),
            "indeterminate_eval_facelet_ids": list(
                self.indeterminate_eval_facelet_ids
            ),
            "extra_visible_ids": list(self.extra_visible_ids),
            "extra_pose_area": self.extra_pose_area,
            "extra_output_area": self.extra_output_area,
            "invalid_extra_ids": list(self.invalid_extra_ids),
            "pose_pass": self.pose_pass,
            "output_pass": self.output_pass,
            "system_pass": self.system_pass,
            "failure_reason": list(self.failure_reason),
            "gt_annotation_status": self.gt_annotation_status,
        }


def _terminal_result(
    status: FrameStatus,
    frame_id: Optional[str],
    reasons: Sequence[str],
    *,
    gt_visible_ids: Sequence[int] = (),
    gt_eval_ids: Sequence[int] = (),
    gt_grazing_ids: Sequence[int] = (),
    angles: Optional[Mapping[int, float]] = None,
    gt_annotation_status: str = "VERIFIED",
) -> FrameEvaluation:
    return FrameEvaluation(
        metric_version=METRIC_VERSION,
        frame_id=frame_id,
        status=status,
        identity_correct_eval=False,
        gt_visible_ids=tuple(sorted(gt_visible_ids)),
        gt_eval_ids=tuple(sorted(gt_eval_ids)),
        gt_grazing_ids=tuple(sorted(gt_grazing_ids)),
        gt_view_angle_deg_by_id=dict(angles or {}),
        exclusion_reason_by_id={
            int(i): "GT_GRAZING_ALPHA_GE_80" for i in gt_grazing_ids
        },
        facelets={},
        min_pose_iou_eval=None,
        min_output_iou_eval=None,
        worst_eval_facelet_id=None,
        failed_eval_facelet_ids=(),
        indeterminate_eval_facelet_ids=(),
        extra_visible_ids=(),
        extra_pose_area=0,
        extra_output_area=0,
        invalid_extra_ids=(),
        pose_pass=False,
        output_pass=False,
        system_pass=False,
        failure_reason=tuple(reasons),
        gt_annotation_status=gt_annotation_status,
    )


def _binary_mask(
    value: Any, expected_shape: Optional[Tuple[int, int]]
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    try:
        array = np.asarray(value)
    except Exception as exc:  # pragma: no cover - defensive adapter boundary
        return None, f"MASK_ARRAY_ERROR:{type(exc).__name__}"
    if array.ndim != 2 or array.shape[0] <= 0 or array.shape[1] <= 0:
        return None, "MASK_MUST_BE_NONEMPTY_2D"
    if expected_shape is not None and tuple(array.shape) != expected_shape:
        return None, "MASK_SHAPE_MISMATCH"
    if array.dtype == np.bool_:
        return array.astype(bool, copy=False), None
    if not np.issubdtype(array.dtype, np.number):
        return None, "MASK_DTYPE_NOT_NUMERIC"
    if not bool(np.all(np.isfinite(array))):
        return None, "MASK_NONFINITE"
    unique = np.unique(array)
    allowed = np.array([0, 1, 255]) if np.issubdtype(array.dtype, np.integer) else np.array([0.0, 1.0])
    if not bool(np.all(np.isin(unique, allowed))):
        return None, "MASK_NOT_BINARY"
    return array != 0, None


def _vector(table: VectorTable, physical_id: int) -> Optional[np.ndarray]:
    try:
        value = table[physical_id]
    except (KeyError, IndexError, TypeError):
        return None
    try:
        result = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if result.shape != (3,) or not bool(np.all(np.isfinite(result))):
        return None
    return result


def _validated_rigid_transform(
    rotation: np.ndarray, translation: np.ndarray
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    try:
        rotation = np.asarray(rotation, dtype=np.float64)
        translation = np.asarray(translation, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None, None, "GT_TRANSFORM_NOT_NUMERIC"
    if rotation.shape != (3, 3) or translation.shape != (3,):
        return None, None, "GT_TRANSFORM_SHAPE_INVALID"
    if not (
        bool(np.all(np.isfinite(rotation)))
        and bool(np.all(np.isfinite(translation)))
    ):
        return None, None, "GT_TRANSFORM_NONFINITE"
    if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-7):
        return None, None, "GT_ROTATION_NOT_ORTHONORMAL"
    if not math.isclose(float(np.linalg.det(rotation)), 1.0, rel_tol=0.0, abs_tol=1e-7):
        return None, None, "GT_ROTATION_NOT_PROPER"
    return rotation, translation, None


def _gt_angles_and_partition(
    visible_ids: Sequence[int],
    centers: VectorTable,
    normals: VectorTable,
    rotation: np.ndarray,
    translation: np.ndarray,
    angle_intervals: Optional[Mapping[int, Tuple[float, float]]],
) -> Tuple[Dict[int, float], Tuple[int, ...], Tuple[int, ...], Tuple[str, ...]]:
    angles: Dict[int, float] = {}
    eval_ids = []
    grazing_ids = []
    errors = []

    for physical_id in visible_ids:
        center = _vector(centers, physical_id)
        normal = _vector(normals, physical_id)
        if center is None or normal is None:
            errors.append(f"GT_GEOMETRY_MISSING_OR_INVALID:{physical_id}")
            continue
        normal_length = float(np.linalg.norm(normal))
        point_cam = rotation @ center + translation
        point_length = float(np.linalg.norm(point_cam))
        if normal_length <= 0.0 or point_length <= 0.0:
            errors.append(f"GT_GEOMETRY_ZERO_VECTOR:{physical_id}")
            continue
        if point_cam[2] <= 0.0:
            errors.append(f"GT_FACELET_NOT_IN_FRONT_OF_CAMERA:{physical_id}")
            continue
        normal_cam = rotation @ (normal / normal_length)
        view = -point_cam / point_length
        cosine = float(np.clip(np.dot(normal_cam, view), -1.0, 1.0))
        if not math.isfinite(cosine) or cosine <= 0.0:
            errors.append(f"GT_BACKFACING_VISIBLE_FACELET:{physical_id}")
            continue
        angle = math.degrees(math.acos(cosine))
        angles[physical_id] = angle

        if angle_intervals is not None and physical_id in angle_intervals:
            interval = angle_intervals[physical_id]
            try:
                interval_length = len(interval)
            except TypeError:
                interval_length = -1
            if interval_length != 2:
                errors.append(f"GT_ANGLE_INTERVAL_INVALID:{physical_id}")
                continue
            try:
                low, high = float(interval[0]), float(interval[1])
            except (TypeError, ValueError):
                errors.append(f"GT_ANGLE_INTERVAL_INVALID:{physical_id}")
                continue
            if not (
                math.isfinite(low)
                and math.isfinite(high)
                and 0.0 <= low <= high < 90.0
                and low - 1e-9 <= angle <= high + 1e-9
            ):
                errors.append(f"GT_ANGLE_INTERVAL_INVALID:{physical_id}")
                continue
            if low < GRAZING_ANGLE_DEG <= high:
                errors.append(f"GT_ANGLE_INTERVAL_CROSSES_80:{physical_id}")
                continue
            grazing = low >= GRAZING_ANGLE_DEG
        else:
            # Re-normalizing a mathematically unit normal can move its dot
            # product by one ULP.  Compare the recovered GT angle so an exact
            # 80-degree construction remains in the exempt set while 79.999
            # remains in I_eval.
            grazing = angle >= GRAZING_ANGLE_DEG

        (grazing_ids if grazing else eval_ids).append(physical_id)

    return (
        angles,
        tuple(sorted(eval_ids)),
        tuple(sorted(grazing_ids)),
        tuple(errors),
    )


def _identity_status(
    physical_id: int,
    pose_regions: MaskTable,
    statuses: Optional[Mapping[int, Union[IdentityStatus, str, bool, None]]],
) -> IdentityStatus:
    if statuses is None or physical_id not in statuses:
        return (
            IdentityStatus.CORRECT
            if physical_id in pose_regions
            else IdentityStatus.MISSING
        )
    value = statuses[physical_id]
    if isinstance(value, IdentityStatus):
        return value
    if value is True:
        return IdentityStatus.CORRECT
    if value is False:
        return IdentityStatus.INCORRECT
    if value is None:
        return IdentityStatus.UNKNOWN
    try:
        return IdentityStatus(str(value).upper())
    except ValueError:
        return IdentityStatus.UNKNOWN


def _exact_areas(gt: np.ndarray, pred: np.ndarray) -> Tuple[int, int, int, int, float]:
    gt_area = int(np.count_nonzero(gt))
    pred_area = int(np.count_nonzero(pred))
    intersection = int(np.count_nonzero(gt & pred))
    union = gt_area + pred_area - intersection
    # Every scored GT region has positive area, hence union cannot be zero.
    iou = float(intersection / union)
    return gt_area, pred_area, intersection, union, iou


def _minimum(values: Mapping[int, Optional[float]], ids: Sequence[int]) -> Optional[float]:
    finite = [
        float(values[i])
        for i in ids
        if values.get(i) is not None and math.isfinite(float(values[i]))
    ]
    return min(finite) if finite else None


def evaluate_facelet_frame(
    *,
    gt_projected_regions: MaskTable,
    pose_projected_regions: MaskTable,
    output_projected_regions: MaskTable,
    gt_centers_model: VectorTable,
    gt_normals_model: VectorTable,
    gt_rotation_model_to_camera: np.ndarray,
    gt_translation_model_to_camera: np.ndarray,
    gt_external_occlusion_mask: Optional[np.ndarray] = None,
    identity_status_by_id: Optional[
        Mapping[int, Union[IdentityStatus, str, bool, None]]
    ] = None,
    gt_view_angle_interval_deg_by_id: Optional[
        Mapping[int, Tuple[float, float]]
    ] = None,
    has_final_state: bool = True,
    gt_annotation_status: str = "VERIFIED",
    frame_id: Optional[str] = None,
) -> FrameEvaluation:
    """Evaluate one frame using exact raster masks and GT-only exemption sets.

    ``gt_projected_regions`` are depth-resolved self-visible ``G_i(T_gt)`` masks.
    ``pose_projected_regions`` and ``output_projected_regions`` are predictions
    keyed by their claimed physical IDs.  The latter normally equals the pose
    projection intersected with the submitted visible mask.  All three are
    cropped only by the independent GT external-occlusion mask; predictions are
    never cropped to a GT cube silhouette.
    """

    annotation_status = str(gt_annotation_status).upper()
    if annotation_status != "VERIFIED":
        return _terminal_result(
            FrameStatus.GT_UNCERTAIN,
            frame_id,
            ("GT_ANNOTATION_NOT_VERIFIED",),
            gt_annotation_status=annotation_status,
        )

    invalid_gt_ids = [
        physical_id
        for physical_id in gt_projected_regions
        if not isinstance(physical_id, int)
        or isinstance(physical_id, bool)
        or physical_id not in _VALID_FACELET_IDS
    ]
    if invalid_gt_ids:
        return _terminal_result(
            FrameStatus.GT_UNCERTAIN,
            frame_id,
            ("GT_PHYSICAL_ID_OUT_OF_RANGE",),
            gt_annotation_status=annotation_status,
        )

    shape: Optional[Tuple[int, int]] = None
    gt_masks: Dict[int, np.ndarray] = {}
    for physical_id, raw_mask in gt_projected_regions.items():
        mask, error = _binary_mask(raw_mask, shape)
        if error is not None:
            return _terminal_result(
                FrameStatus.GT_UNCERTAIN,
                frame_id,
                (f"INVALID_GT_MASK:{physical_id}:{error}",),
                gt_annotation_status=annotation_status,
            )
        assert mask is not None
        shape = tuple(mask.shape)
        gt_masks[physical_id] = mask

    if gt_external_occlusion_mask is not None:
        occlusion, error = _binary_mask(gt_external_occlusion_mask, shape)
        if error is not None:
            return _terminal_result(
                FrameStatus.GT_UNCERTAIN,
                frame_id,
                (f"INVALID_GT_EXTERNAL_OCCLUSION:{error}",),
                gt_annotation_status=annotation_status,
            )
        assert occlusion is not None
        if shape is None:
            shape = tuple(occlusion.shape)
    elif shape is not None:
        occlusion = np.zeros(shape, dtype=bool)
    else:
        occlusion = None

    if occlusion is not None:
        unoccluded = ~occlusion
        gt_visible_masks = {
            physical_id: mask & unoccluded
            for physical_id, mask in gt_masks.items()
        }
    else:
        unoccluded = None
        gt_visible_masks = gt_masks

    visible_ids = tuple(
        sorted(
            physical_id
            for physical_id, mask in gt_visible_masks.items()
            if int(np.count_nonzero(mask)) > 0
        )
    )
    if not visible_ids:
        return _terminal_result(
            FrameStatus.UNSCORABLE_NO_VISIBLE_GT,
            frame_id,
            ("NO_VISIBLE_GT_FACELET",),
            gt_annotation_status=annotation_status,
        )

    rotation, translation, transform_error = _validated_rigid_transform(
        gt_rotation_model_to_camera, gt_translation_model_to_camera
    )
    if transform_error is not None:
        return _terminal_result(
            FrameStatus.GT_UNCERTAIN,
            frame_id,
            (transform_error,),
            gt_visible_ids=visible_ids,
            gt_annotation_status=annotation_status,
        )
    assert rotation is not None and translation is not None
    angles, eval_ids, grazing_ids, geometry_errors = _gt_angles_and_partition(
        visible_ids,
        gt_centers_model,
        gt_normals_model,
        rotation,
        translation,
        gt_view_angle_interval_deg_by_id,
    )
    if geometry_errors:
        return _terminal_result(
            FrameStatus.GT_UNCERTAIN,
            frame_id,
            geometry_errors,
            gt_visible_ids=visible_ids,
            angles=angles,
            gt_annotation_status=annotation_status,
        )
    assert shape is not None
    zero_mask = np.zeros(shape, dtype=bool)
    pose_masks: Dict[int, Optional[np.ndarray]] = {}
    output_masks: Dict[int, Optional[np.ndarray]] = {}
    pose_errors: Dict[int, str] = {}
    output_errors: Dict[int, str] = {}
    for physical_id in visible_ids:
        if physical_id in pose_projected_regions:
            mask, error = _binary_mask(pose_projected_regions[physical_id], shape)
            pose_masks[physical_id] = mask
            if error is not None:
                pose_errors[physical_id] = error
        else:
            pose_masks[physical_id] = zero_mask
            pose_errors[physical_id] = "MISSING"

        if physical_id in output_projected_regions:
            mask, error = _binary_mask(output_projected_regions[physical_id], shape)
            output_masks[physical_id] = mask
            if error is not None:
                output_errors[physical_id] = error
        else:
            output_masks[physical_id] = zero_mask
            output_errors[physical_id] = "MISSING"

    facelets: Dict[int, FaceletEvaluation] = {}
    failure_reasons = []
    failed_ids = set()
    indeterminate_ids = set()
    pose_ious: Dict[int, Optional[float]] = {}
    output_ious: Dict[int, Optional[float]] = {}

    if not has_final_state:
        failure_reasons.append("NO_UNIQUE_FINAL_STATE")

    for physical_id in visible_ids:
        gt = gt_visible_masks[physical_id]
        identity = _identity_status(
            physical_id, pose_projected_regions, identity_status_by_id
        )
        grazing = physical_id in grazing_ids
        diagnostic_reasons = []

        pose_mask = pose_masks[physical_id]
        if pose_mask is not None:
            if unoccluded is not None:
                pose_mask = pose_mask & unoccluded
            pose_stats = _exact_areas(gt, pose_mask)
            _, pose_area, pose_intersection, pose_union, pose_iou = pose_stats
            pose_bounds = IoUBounds.exact(pose_iou)
            pose_metric_decision = classify_iou_bounds(pose_bounds)
        else:
            pose_area = pose_intersection = pose_union = None
            pose_iou = None
            pose_metric_decision = MetricDecision.INDETERMINATE
            diagnostic_reasons.append(
                f"INVALID_POSE_REGION:{pose_errors[physical_id]}"
            )

        output_mask = output_masks[physical_id]
        if output_mask is not None:
            if unoccluded is not None:
                output_mask = output_mask & unoccluded
            output_stats = _exact_areas(gt, output_mask)
            _, output_area, output_intersection, output_union, output_iou = output_stats
            output_bounds = IoUBounds.exact(output_iou)
            output_metric_decision = classify_iou_bounds(output_bounds)
        else:
            output_area = output_intersection = output_union = None
            output_iou = None
            output_metric_decision = MetricDecision.INDETERMINATE
            diagnostic_reasons.append(
                f"INVALID_OUTPUT_REGION:{output_errors[physical_id]}"
            )

        pose_ious[physical_id] = pose_iou
        output_ious[physical_id] = output_iou

        if grazing:
            pose_decision = MetricDecision.EXEMPT
            output_decision = MetricDecision.EXEMPT
        elif not has_final_state or identity is not IdentityStatus.CORRECT:
            pose_decision = MetricDecision.FAIL
            output_decision = MetricDecision.FAIL
        else:
            pose_decision = pose_metric_decision
            output_decision = output_metric_decision

        if not grazing:
            if identity is not IdentityStatus.CORRECT:
                failure_reasons.append(
                    f"IDENTITY_{identity.value}:{physical_id}"
                )
            if pose_errors.get(physical_id) == "MISSING":
                failure_reasons.append(f"MISSING_POSE_REGION:{physical_id}")
            if output_errors.get(physical_id) == "MISSING":
                failure_reasons.append(f"MISSING_OUTPUT_REGION:{physical_id}")
            if pose_decision is MetricDecision.FAIL:
                failed_ids.add(physical_id)
                if pose_iou is not None and pose_iou <= IOU_THRESHOLD:
                    failure_reasons.append(
                        f"POSE_IOU_LE_0_75:{physical_id}"
                    )
            elif pose_decision is MetricDecision.INDETERMINATE:
                indeterminate_ids.add(physical_id)
                failure_reasons.append(f"POSE_METRIC_INDETERMINATE:{physical_id}")
            if output_decision is MetricDecision.FAIL:
                failed_ids.add(physical_id)
                if output_iou is not None and output_iou <= IOU_THRESHOLD:
                    failure_reasons.append(
                        f"OUTPUT_IOU_LE_0_75:{physical_id}"
                    )
            elif output_decision is MetricDecision.INDETERMINATE:
                indeterminate_ids.add(physical_id)
                failure_reasons.append(f"OUTPUT_METRIC_INDETERMINATE:{physical_id}")

        area_precision_status = (
            "EXACT_RASTER"
            if pose_mask is not None and output_mask is not None
            else "INDETERMINATE"
        )
        facelets[physical_id] = FaceletEvaluation(
            physical_id=physical_id,
            gt_view_angle_deg=angles[physical_id],
            grazing_exempt=grazing,
            exclusion_reason=("GT_GRAZING_ALPHA_GE_80" if grazing else None),
            identity_status=identity,
            gt_area=int(np.count_nonzero(gt)),
            pose_pred_area=pose_area,
            pose_intersection_area=pose_intersection,
            pose_union_area=pose_union,
            pose_iou=pose_iou,
            pose_decision=pose_decision,
            output_pred_area=output_area,
            output_intersection_area=output_intersection,
            output_union_area=output_union,
            output_iou=output_iou,
            output_decision=output_decision,
            area_precision_status=area_precision_status,
            diagnostic_reasons=tuple(diagnostic_reasons),
        )

    pose_pass = bool(eval_ids) and has_final_state and all(
        facelets[i].pose_decision is MetricDecision.PASS for i in eval_ids
    )
    output_pass = bool(eval_ids) and has_final_state and all(
        facelets[i].output_decision is MetricDecision.PASS for i in eval_ids
    )
    system_pass = pose_pass and output_pass
    if pose_pass and not output_pass and any(
        facelets[i].output_decision is MetricDecision.FAIL for i in eval_ids
    ):
        failure_reasons.append("MASK_OUTPUT_FAILURE")

    has_determinate_failure = (not has_final_state) or bool(failed_ids)
    if not eval_ids:
        status = FrameStatus.UNSCORABLE_NO_EVALUABLE_GT
        failure_reasons.append("NO_NON_GRAZING_GT_FACELET")
    elif system_pass:
        status = FrameStatus.PASS
    elif has_determinate_failure:
        status = FrameStatus.FAIL
    else:
        status = FrameStatus.METRIC_INDETERMINATE

    def extra_diagnostics(regions: MaskTable) -> Tuple[set, int, set]:
        ids = set()
        area = 0
        invalid = set()
        for physical_id, raw_mask in regions.items():
            if physical_id in visible_ids:
                continue
            mask, error = _binary_mask(raw_mask, shape)
            if error is not None:
                invalid.add(physical_id)
                continue
            assert mask is not None
            if unoccluded is not None:
                mask = mask & unoccluded
            count = int(np.count_nonzero(mask))
            if count > 0:
                ids.add(physical_id)
                area += count
        return ids, area, invalid

    extra_pose_ids, extra_pose_area, invalid_pose_extra = extra_diagnostics(
        pose_projected_regions
    )
    extra_output_ids, extra_output_area, invalid_output_extra = extra_diagnostics(
        output_projected_regions
    )
    extra_ids = extra_pose_ids | extra_output_ids
    invalid_extra = invalid_pose_extra | invalid_output_extra

    min_pose = _minimum(pose_ious, eval_ids)
    min_output = _minimum(output_ious, eval_ids)
    worst_candidates = [
        (value, physical_id)
        for physical_id in eval_ids
        for value in (pose_ious.get(physical_id), output_ious.get(physical_id))
        if value is not None and math.isfinite(value)
    ]
    worst_id = min(worst_candidates)[1] if worst_candidates else None
    identity_correct = bool(eval_ids) and all(
        facelets[i].identity_status is IdentityStatus.CORRECT for i in eval_ids
    )

    return FrameEvaluation(
        metric_version=METRIC_VERSION,
        frame_id=frame_id,
        status=status,
        identity_correct_eval=identity_correct,
        gt_visible_ids=visible_ids,
        gt_eval_ids=eval_ids,
        gt_grazing_ids=grazing_ids,
        gt_view_angle_deg_by_id=angles,
        exclusion_reason_by_id={
            i: "GT_GRAZING_ALPHA_GE_80" for i in grazing_ids
        },
        facelets=facelets,
        min_pose_iou_eval=min_pose,
        min_output_iou_eval=min_output,
        worst_eval_facelet_id=worst_id,
        failed_eval_facelet_ids=tuple(sorted(failed_ids)),
        indeterminate_eval_facelet_ids=tuple(sorted(indeterminate_ids)),
        extra_visible_ids=tuple(sorted(extra_ids)),
        extra_pose_area=extra_pose_area,
        extra_output_area=extra_output_area,
        invalid_extra_ids=tuple(sorted(invalid_extra, key=str)),
        pose_pass=pose_pass,
        output_pass=output_pass,
        system_pass=system_pass,
        failure_reason=tuple(dict.fromkeys(failure_reasons)),
        gt_annotation_status=annotation_status,
    )


def summarize_facelet_frames(results: Sequence[FrameEvaluation]) -> Dict[str, Any]:
    """Return the six mutually exclusive counts and both required rates."""

    counts = {status: 0 for status in FrameStatus}
    for result in results:
        counts[result.status] += 1
    total = len(results)
    evaluable = (
        counts[FrameStatus.PASS]
        + counts[FrameStatus.FAIL]
        + counts[FrameStatus.METRIC_INDETERMINATE]
    )
    return {
        "metric_version": METRIC_VERSION,
        "N_total": total,
        "N_pass": counts[FrameStatus.PASS],
        "N_fail": counts[FrameStatus.FAIL],
        "N_no_visible_gt": counts[FrameStatus.UNSCORABLE_NO_VISIBLE_GT],
        "N_no_evaluable_gt": counts[
            FrameStatus.UNSCORABLE_NO_EVALUABLE_GT
        ],
        "N_gt_uncertain": counts[FrameStatus.GT_UNCERTAIN],
        "N_metric_indeterminate": counts[FrameStatus.METRIC_INDETERMINATE],
        "conservative_pass_rate": (
            counts[FrameStatus.PASS] / total if total else None
        ),
        "evaluable_subset_pass_rate": (
            counts[FrameStatus.PASS] / evaluable if evaluable else None
        ),
    }
