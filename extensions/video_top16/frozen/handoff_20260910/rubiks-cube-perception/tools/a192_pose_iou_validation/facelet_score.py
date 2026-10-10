"""Render and score pose-only facelet projections under the frozen IoU rule."""
from __future__ import annotations

import cv2
import numpy as np

from core.metrics.facelet_geometry import build_facelet_geometry, render_facelet_regions
from core.metrics.facelet_iou import evaluate_facelet_frame

from .scene_generator import Scene
from .solver_adapter import SolveResult
from .cubie_visibility import render_facelet_masks_with_cubie_depth


def _output_turn(result: SolveResult) -> tuple[str | None, float, float]:
    output = result.output
    axis = output.get("axis")
    if axis not in ("x", "y", "z"):
        axis = "z" if result.solver == "anonymous_v1" and (
            abs(float(output.get("theta1_deg") or 0.0)) > 1e-9 or
            abs(float(output.get("theta2_deg") or 0.0)) > 1e-9
        ) else None
    theta1 = float(output.get("theta1_deg") or 0.0) if axis is not None else 0.0
    theta2 = float(output.get("theta2_deg") or 0.0) if axis is not None else 0.0
    return axis, theta1, theta2


def _raster(render, width: int, height: int) -> dict[int, np.ndarray]:
    masks: dict[int, np.ndarray] = {}
    for physical_id, region in render.regions_by_physical_id.items():
        mask = np.zeros((height, width), dtype=np.uint8)
        for polygon in region.polygons_xy:
            vertices = np.rint(np.asarray(polygon, dtype=np.float64)).astype(np.int32)
            if len(vertices) >= 3:
                cv2.fillPoly(mask, [vertices], 1)
        if int(mask.sum()):
            masks[int(physical_id)] = mask.astype(bool)
    return masks


def render_prediction(scene: Scene, result: SolveResult, scale: int = 1):
    if not result.success:
        return None, None
    output = result.output
    axis, theta1, theta2 = _output_turn(result)
    K = scene.K * float(scale)
    K[2, 2] = 1.0
    R, _ = cv2.Rodrigues(np.asarray(output["rvec"], dtype=np.float64).reshape(3, 1))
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


def evaluate_result(scene: Scene, result: SolveResult) -> dict:
    if not result.success:
        return {
            "status": "NO_UNIQUE_FINAL_STATE",
            "pose_pass": False,
            "output_pass": False,
            "system_pass": False,
            "threshold_sensitive": False,
            "facelets": {},
        }
    rotation_gt, _ = cv2.Rodrigues(scene.rvec_gt)
    gt_masks = render_facelet_masks_with_cubie_depth(
        scene, scene.gt_geometry, scene.gt_render,
        scene.rvec_gt, scene.tvec_gt, scene.K, scale=1,
        active_axis=scene.axis,
        positive_layer_angle_deg=scene.theta1_deg,
        negative_layer_angle_deg=scene.theta2_deg,
    )
    geometry, rendered = render_prediction(scene, result, scale=1)
    if geometry is None or rendered is None or rendered.status.value != "OK":
        return {
            "status": "PREDICTION_RENDER_FAILED",
            "pose_pass": False,
            "output_pass": False,
            "system_pass": False,
            "threshold_sensitive": False,
            "facelets": {},
        }
    pred_masks = render_facelet_masks_with_cubie_depth(
        scene, geometry, rendered,
        np.asarray(result.output["rvec"]), np.asarray(result.output["tvec"]),
        scene.K, scale=1,
        active_axis=_output_turn(result)[0],
        positive_layer_angle_deg=_output_turn(result)[1],
        negative_layer_angle_deg=_output_turn(result)[2],
    )
    one = evaluate_facelet_frame(
        gt_projected_regions=gt_masks,
        pose_projected_regions=pred_masks,
        output_projected_regions=pred_masks,
        gt_centers_model={i: scene.gt_geometry.centers_model[i] for i in range(54)},
        gt_normals_model={i: scene.gt_geometry.normals_model[i] for i in range(54)},
        gt_rotation_model_to_camera=rotation_gt,
        gt_translation_model_to_camera=scene.tvec_gt,
        identity_status_by_id={i: "CORRECT" for i in range(54)},
        frame_id=str(scene.scene_id),
        gt_annotation_status="VERIFIED",
    )
    # Compare native and 2x raster decisions. This is a sensitivity label, not
    # a second answer selected after looking at the result.
    gt_geometry2 = build_facelet_geometry(
        scene.physical_to_slot,
        active_axis=scene.axis,
        positive_layer_angle_deg=scene.theta1_deg,
        negative_layer_angle_deg=scene.theta2_deg,
    )
    K2 = scene.K * 2.0
    K2[2, 2] = 1.0
    gt_render2 = render_facelet_regions(
        gt_geometry2,
        camera_matrix=K2,
        rotation_model_to_camera=rotation_gt,
        translation_model_to_camera=scene.tvec_gt,
        image_size=(scene.width * 2, scene.height * 2),
    )
    gt2 = render_facelet_masks_with_cubie_depth(
        scene, gt_geometry2, gt_render2,
        scene.rvec_gt, scene.tvec_gt, K2, scale=2,
        active_axis=scene.axis,
        positive_layer_angle_deg=scene.theta1_deg,
        negative_layer_angle_deg=scene.theta2_deg,
    )
    geometry2, render2 = render_prediction(scene, result, scale=2)
    pred_axis, pred_theta1, pred_theta2 = _output_turn(result)
    pred2 = render_facelet_masks_with_cubie_depth(
        scene, geometry2, render2,
        np.asarray(result.output["rvec"]), np.asarray(result.output["tvec"]),
        K2, scale=2,
        active_axis=pred_axis,
        positive_layer_angle_deg=pred_theta1,
        negative_layer_angle_deg=pred_theta2,
    ) if render2 is not None else {}
    two = evaluate_facelet_frame(
        gt_projected_regions=gt2,
        pose_projected_regions=pred2,
        output_projected_regions=pred2,
        gt_centers_model={i: scene.gt_geometry.centers_model[i] for i in range(54)},
        gt_normals_model={i: scene.gt_geometry.normals_model[i] for i in range(54)},
        gt_rotation_model_to_camera=rotation_gt,
        gt_translation_model_to_camera=scene.tvec_gt,
        identity_status_by_id={i: "CORRECT" for i in range(54)},
        frame_id=str(scene.scene_id),
        gt_annotation_status="VERIFIED",
    )
    facelets = {str(i): f.to_dict() for i, f in one.facelets.items()}
    sensitive = False
    for i in set(one.facelets) | set(two.facelets):
        a = one.facelets.get(i); b = two.facelets.get(i)
        if a is None or b is None or a.grazing_exempt:
            continue
        if a.output_iou is None or b.output_iou is None:
            sensitive = True
            continue
        if (a.output_iou > .75) != (b.output_iou > .75) or min(abs(a.output_iou - .75), abs(b.output_iou - .75)) < .01:
            sensitive = True
    return {
        "status": one.status.value,
        "pose_pass": bool(one.pose_pass),
        "output_pass": bool(one.output_pass),
        "system_pass": bool(one.system_pass),
        "threshold_sensitive": sensitive,
        "min_output_iou_eval": one.min_output_iou_eval,
        "failed_eval_facelet_ids": list(one.failed_eval_facelet_ids),
        "grazing_ids": list(one.gt_grazing_ids),
        "eval_ids": list(one.gt_eval_ids),
        "facelets": facelets,
    }
