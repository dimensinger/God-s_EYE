"""Continuous geometric GT trajectories; independent of detector image synthesis.

Only the evaluator uses Scene. Solver observations are separately stripped of
GT fields. Visibility is recomputed every frame, including frames with no usable
points; no difficult frame is resampled or removed.
"""
from dataclasses import replace
import itertools
import numpy as np
import cv2
from core.metrics.facelet_geometry import build_facelet_geometry, render_facelet_regions
from core.utils.cube_model import CENTERS_3D, CORNERS_3D_BASE, HALF, get_dynamic_corners
from .scene_generator import (_build_mesh, _axis_rotation, _visible_points,
                              _project_bbox, generate_scene)


def frame_from_state(base, frame_id, rvec, tvec, axis, theta1, theta2):
    rvec, tvec = np.asarray(rvec).reshape(3,1), np.asarray(tvec).reshape(3)
    R = cv2.Rodrigues(rvec)[0]
    mesh = _build_mesh(axis, theta1, theta2)
    corners = get_dynamic_corners(axis or 'z',theta1,theta2)
    coords = np.asarray(list(itertools.product((-1,0,1),repeat=3)))
    center_owners = np.array([np.flatnonzero(np.all(coords==np.sign(p),axis=1))[0]
                              for p in CENTERS_3D])
    corner_owners = np.array([np.flatnonzero(np.all(coords==np.sign(p),axis=1))[0]
                              for p in CORNERS_3D_BASE])
    normals = []
    for p in CORNERS_3D_BASE:
        rotation = np.eye(3)
        if axis is not None:
            positive = p['xyz'.index(axis)] > 0
            rotation = _axis_rotation(axis, np.radians(-theta1 if positive else theta2))
        normals.append(np.diag(np.sign(p)) @ rotation.T)
    cv = _visible_points(CENTERS_3D,(CENTERS_3D/HALF)[:,None,:],center_owners,
                         mesh,rvec,tvec,base.K,base.width,base.height)
    vv = _visible_points(corners,np.asarray(normals),corner_owners,
                         mesh,rvec,tvec,base.K,base.width,base.height)
    geometry = build_facelet_geometry(base.physical_to_slot,active_axis=axis,
        positive_layer_angle_deg=theta1,negative_layer_angle_deg=theta2)
    render = render_facelet_regions(geometry,camera_matrix=base.K,
        rotation_model_to_camera=R,translation_model_to_camera=tvec,
        image_size=(base.width,base.height))
    x0,y0,x1,y1 = _project_bbox(mesh,rvec,tvec,base.K)
    return replace(base,scene_id=frame_id,rvec_gt=rvec,tvec_gt=tvec,axis=axis,
        theta1_deg=float(theta1),theta2_deg=float(theta2),gt_geometry=geometry,
        gt_render=render,cube_bbox=(x0,y0,x1-x0,y1-y0),
        centers_xy=cv2.projectPoints(CENTERS_3D,rvec,tvec,base.K,None)[0].reshape(-1,2),
        corners_xy=cv2.projectPoints(corners,rvec,tvec,base.K,None)[0].reshape(-1,2),
        gt_visible_center_mask=cv,gt_visible_corner_mask=vv)


def generate_sequence(sequence_id, seed, *, frames=20, fps=30., mode='translation'):
    if fps <= 0 or frames <= 0:
        raise ValueError('positive frame count and FPS required')
    base = generate_scene(sequence_id,seed)
    R0 = cv2.Rodrigues(base.rvec_gt)[0]
    for frame_id in range(frames):
        t = frame_id/fps
        translation = base.tvec_gt.copy()
        rotation = R0.copy()
        axis, a, b = 'z', 12., -8.
        if mode in ('translation','dropout'):
            translation[0] += 60.*t*translation[2]/base.K[0,0]
            rotation = cv2.Rodrigues(np.array([0.,np.radians(10.)*t,0.]))[0] @ rotation
        elif mode == 'layer':
            a += 30.*t
        elif mode == 'quarter_turn_switch':
            if t <= .5:
                a,b = 180.*t,0.
            else:
                axis,a,b = 'x',90.*(t-.5),0.
            # Identity-free white shell permits settled 90deg slot permutation;
            # physical colour identity is deliberately not claimed here.
        elif mode != 'static':
            raise ValueError(mode)
        yield t, frame_from_state(base,frame_id,cv2.Rodrigues(rotation)[0],translation,axis,a,b)


def make_observation(scene,timestamp_s,*,seed,sigma_px=1.,dropout=False,
                     count_errors=False,bbox_noise=True):
    rng = np.random.default_rng(seed)
    vertices = scene.corners_xy[scene.gt_visible_corner_mask].copy()
    centers = scene.centers_xy[scene.gt_visible_center_mask].copy()
    result = []
    for points in (vertices,centers):
        points += rng.normal(0,sigma_px,points.shape)
        if count_errors:
            points = points[rng.random(len(points)) >= .1]
            if rng.random() < .1:
                points = np.vstack((points,np.asarray(scene.cube_bbox[:2])+
                                    rng.random(2)*np.asarray(scene.cube_bbox[2:])))
        if dropout:
            points = np.empty((0,2))
        result.append(points.tolist())
    box = np.asarray(scene.cube_bbox,dtype=float).copy()
    if bbox_noise:
        box[:2] += rng.normal(0,3,2)
        box[2:] *= np.exp(rng.normal(0,.05,2))
    return {'frame_id':scene.scene_id,'timestamp_s':float(timestamp_s),
            'K':scene.K.tolist(),'image_size':[scene.width,scene.height],
            'vertices_xy':result[0],'centers_xy':result[1],
            'detector_bbox_xyxy':[box[0],box[1],box[0]+box[2],box[1]+box[3]],
            'bbox_source':'synthetic_detector_observation'}
