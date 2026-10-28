"""Unfiltered-keypoint adapter over the colleague-derived production geometry."""
from __future__ import annotations
import itertools
import cv2
import numpy as np
from core.metrics.facelet_geometry import build_facelet_geometry, render_facelet_regions
from core.utils.cube_model import CENTERS_3D, CORNERS_3D_BASE, HALF, get_dynamic_corners, camera_matrix
from tools.a192_pose_iou_validation.scene_generator import (
    Scene, _AXES, _AXIS_INDEX, _axis_rotation, _build_mesh, _project_bbox,
    _state_mapping, _uniform_rotation, _visible_points)

def generate_scene_unfiltered(scene_id: int, seed: int, width=1280, height=720, max_attempts=200):
    """Reject invalid camera/render states, never reject by visible point count."""
    rng = np.random.default_rng(seed)
    K = camera_matrix(width, height, focal_mm=13.0, sensor_h_mm=24.0).astype(np.float64)
    rejected = {"outside": 0, "render": 0}
    for attempt in range(max_attempts):
        mode = rng.choice(("static", "single", "double"), p=(.2, .6, .2))
        axis = None if mode == "static" else _AXES[int(rng.integers(0, 3))]
        theta1 = 0. if mode == "static" else float(rng.uniform(3., 45.) * rng.choice((-1, 1)))
        theta2 = 0. if mode != "double" else float(rng.uniform(3., 45.) * rng.choice((-1, 1)))
        moves, mapping = _state_mapping(rng, int(rng.integers(0, 21)))
        mesh = _build_mesh(axis, theta1, theta2)
        rvec = cv2.Rodrigues(_uniform_rotation(rng))[0]
        R = cv2.Rodrigues(rvec)[0]
        desired = float(rng.uniform(.15, .45) * min(width, height))
        z = max(5., float(K[0, 0]) * 3.2 / desired)
        tvec = np.array([0., 0., z])
        for _ in range(2):
            box = _project_bbox(mesh, rvec, tvec, K)
            z *= max(min(box[2]-box[0], box[3]-box[1]), 1.) / desired
            tvec[2] = z
        offset = rng.uniform(-.08, .08, 2) * min(width, height)
        tvec[:2] = offset * tvec[2] / K[0, 0]
        box = _project_bbox(mesh, rvec, tvec, K)
        if box[2] < -.03*width or box[0] > 1.03*width or box[3] < -.03*height or box[1] > 1.03*height:
            rejected["outside"] += 1
            continue
        bbox = (int(round(box[0])), int(round(box[1])), int(round(box[2]-box[0])), int(round(box[3]-box[1])))
        coords = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)))
        centers = CENTERS_3D.astype(np.float64)
        center_owners = np.array([np.flatnonzero(np.all(coords == np.sign(p/HALF), axis=1))[0] for p in centers])
        corners = get_dynamic_corners(axis or "x", theta1, theta2).astype(np.float64)
        corner_normals = np.zeros((8, 3, 3))
        for i, point in enumerate(CORNERS_3D_BASE):
            coord = np.sign(point).astype(np.int8)
            turn = np.eye(3)
            if axis is not None:
                layer = int(coord[_AXIS_INDEX[axis]])
                if layer == 1: turn = _axis_rotation(axis, -np.radians(theta1))
                elif layer == -1: turn = _axis_rotation(axis, np.radians(theta2))
            corner_normals[i] = np.diag(coord.astype(float)) @ turn.T
        corner_owners = np.array([np.flatnonzero(np.all(coords == np.sign(p), axis=1))[0] for p in CORNERS_3D_BASE])
        cv = _visible_points(centers, (centers/HALF)[:, None, :], center_owners, mesh, rvec, tvec, K, width, height)
        vv = _visible_points(corners, corner_normals, corner_owners, mesh, rvec, tvec, K, width, height)
        geometry = build_facelet_geometry(mapping, active_axis=axis, positive_layer_angle_deg=theta1, negative_layer_angle_deg=theta2)
        render = render_facelet_regions(geometry, camera_matrix=K, rotation_model_to_camera=R,
            translation_model_to_camera=tvec, image_size=(width, height))
        if render.status.value != "OK" or not render.visible_physical_ids:
            rejected["render"] += 1
            continue
        scene = Scene(scene_id, seed, width, height, K, rvec, tvec, axis, theta1, theta2,
            moves, mapping, bbox, cv2.projectPoints(centers,rvec,tvec,K,None)[0].reshape(-1,2),
            np.arange(6,dtype=np.int32), cv2.projectPoints(corners,rvec,tvec,K,None)[0].reshape(-1,2),
            np.arange(8,dtype=np.int32), geometry, render, cv, vv)
        return scene, {"attempts": attempt+1, "rejected": rejected}
    raise RuntimeError(f"could not generate valid scene {scene_id}; rejected={rejected}")

def scene_to_gt(scene: Scene) -> dict:
    return {"scene_id":scene.scene_id,"seed":scene.seed,"width":scene.width,"height":scene.height,
        "K":scene.K.tolist(),"rvec_gt":scene.rvec_gt.ravel().tolist(),"tvec_gt":scene.tvec_gt.tolist(),
        "axis":scene.axis,"theta1_deg":scene.theta1_deg,"theta2_deg":scene.theta2_deg,
        "moves":list(scene.moves),"physical_to_slot":list(scene.physical_to_slot),"cube_bbox":list(scene.cube_bbox),
        "centers_xy":scene.centers_xy.tolist(),"corners_xy":scene.corners_xy.tolist(),
        "visible_centers":scene.gt_visible_center_mask.tolist(),"visible_corners":scene.gt_visible_corner_mask.tolist()}

def scene_from_gt(record: dict) -> Scene:
    axis=record["axis"]; t1=record["theta1_deg"]; t2=record["theta2_deg"]
    K=np.asarray(record["K"],float); r=np.asarray(record["rvec_gt"],float); t=np.asarray(record["tvec_gt"],float)
    geometry=build_facelet_geometry(record["physical_to_slot"],active_axis=axis,
        positive_layer_angle_deg=t1,negative_layer_angle_deg=t2)
    render=render_facelet_regions(geometry,camera_matrix=K,rotation_model_to_camera=cv2.Rodrigues(r)[0],
        translation_model_to_camera=t,image_size=(record["width"],record["height"]))
    return Scene(record["scene_id"],record["seed"],record["width"],record["height"],K,r,t,axis,t1,t2,
        tuple(record["moves"]),tuple(record["physical_to_slot"]),tuple(record["cube_bbox"]),
        np.asarray(record["centers_xy"]),np.arange(6),np.asarray(record["corners_xy"]),np.arange(8),
        geometry,render,np.asarray(record["visible_centers"],bool),np.asarray(record["visible_corners"],bool))
