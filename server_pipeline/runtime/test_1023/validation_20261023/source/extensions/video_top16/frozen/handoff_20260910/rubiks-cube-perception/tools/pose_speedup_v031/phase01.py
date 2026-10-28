"""Offline axis-representation proof and isolated A0 index construction."""
from __future__ import annotations

import json
import itertools
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from core.utils.cube_model import get_dynamic_corners as get_original_corners, CORNERS_3D_BASE, HALF

from tools.a192_pose_iou_validation.scene_generator import _build_mesh, _axis_rotation, _ray_hit
from tools.pose_joint_error.reevaluate_four_conditions import ROTATIONS
from tools.pose_mixed_joint.geometry_adapter import geometry
from tools.pose_speedup_v03.phase00 import lines
from tools.pose_speedup_v03.l0_retrieval import gt_state
from .phase00 import OUT as PHASE00, RUN, TRAIN, INDEX, digest

OUT = RUN / "phase01/A0"


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def common_axis_state(scene):
    q = gt_state({"scene": scene}).copy()
    axis = "xyz".index(scene["axis"] or "z")
    if axis == 2:
        return q, np.eye(3)
    S = next(s for s in ROTATIONS if s[axis, 2] > .5)
    R = cv2.Rodrigues(q[:3])[0]
    q[:3] = cv2.Rodrigues(R @ S)[0].ravel()
    return q, S


def project(points, rvec, tvec, K):
    xy, _ = cv2.projectPoints(np.asarray(points, float), np.asarray(rvec, float),
                              np.asarray(tvec, float), np.asarray(K, float), None)
    return xy.reshape(-1, 2)


def match_error(a, b):
    d = np.linalg.norm(np.asarray(a)[:, None]-np.asarray(b)[None, :], axis=2)
    rr, cc = linear_sum_assignment(d)
    return float(d[rr, cc].max()), rr, cc


def frozen_visibility(axis, theta1, theta2, rvec, tvec, K, width, height):
    rvec = np.asarray(rvec, float)
    tvec = np.asarray(tvec, float)
    base = np.asarray(CORNERS_3D_BASE, float)
    coords = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)))
    corners = get_original_corners(axis or "z", theta1, theta2)
    centers = np.asarray(geometry().CENTERS_3D, float)
    cn = np.zeros((len(base), 3, 3))
    for i, point in enumerate(base):
        coord = np.sign(point)
        side = coord["xyz".index(axis)] if axis else 0
        angle = -np.radians(theta1) if side == 1 else np.radians(theta2) if side == -1 else 0.
        turn = _axis_rotation(axis, angle) if axis and side else np.eye(3)
        cn[i] = np.diag(coord) @ turn.T
    co = np.asarray([int(np.flatnonzero(np.all(coords == np.sign(p), axis=1))[0]) for p in base])
    on = (centers / HALF)[:, None, :]
    oo = np.asarray([int(np.flatnonzero(np.all(coords == np.sign(p / HALF), axis=1))[0]) for p in centers])
    mesh = _build_mesh(axis, theta1, theta2)
    R = cv2.Rodrigues(rvec)[0]
    triangles = (mesh.vertices @ R.T + tvec)[mesh.triangles]
    masks = []
    for points, normals, owners in ((corners, cn, co), (centers, on, oo)):
        xyz = points @ R.T + tvec
        normal_cam = normals @ R.T
        h = xyz @ K.T
        xy = h[:, :2] / h[:, 2:]
        visible = np.zeros(len(points), bool)
        for i, p in enumerate(xyz):
            if p[2] <= 1e-6 or not np.isfinite(xy[i]).all():
                continue
            if not (0 <= xy[i, 0] < width and 0 <= xy[i, 1] < height):
                continue
            if not np.any(normal_cam[i] @ (-p) > 1e-8):
                continue
            if not _ray_hit(p, triangles, mesh.cubie_ids, owners[i]):
                visible[i] = True
        masks.append(visible)
    return tuple(masks)


def check_scene(scene, check_visibility=False):
    q, S = common_axis_state(scene)
    K = np.asarray(scene["K"], float)
    g = geometry()
    axis = scene["axis"]
    original_v = get_original_corners(axis or "z", scene["theta1_deg"], scene["theta2_deg"])
    original_c = g.CENTERS_3D
    canon_v = g.get_dynamic_corners("z", scene["theta1_deg"], scene["theta2_deg"])
    canon_c = g.CENTERS_3D
    pv = project(original_v, scene["rvec_gt"], scene["tvec_gt"], K)
    pc = project(original_c, scene["rvec_gt"], scene["tvec_gt"], K)
    qv = project(canon_v, q[:3], q[3:6], K)
    qc = project(canon_c, q[:3], q[3:6], K)
    v_error, vr, vc = match_error(pv, qv)
    c_error, cr, cc = match_error(pc, qc)
    old_mesh = _build_mesh(axis, scene["theta1_deg"], scene["theta2_deg"])
    new_mesh = _build_mesh("z", scene["theta1_deg"], scene["theta2_deg"])
    R = cv2.Rodrigues(np.asarray(scene["rvec_gt"], float))[0]
    Q = cv2.Rodrigues(q[:3])[0]
    old_xyz = old_mesh.vertices @ R.T + q[3:6]
    new_xyz = new_mesh.vertices @ Q.T + q[3:6]
    surface_error = float(max(cKDTree(old_xyz).query(new_xyz)[0].max(),
                              cKDTree(new_xyz).query(old_xyz)[0].max()))
    # A face can be triangulated along either diagonal after a cube rotation;
    # compare the actual quadrilateral surfaces and their areas.
    faces = np.asarray(((4,5,7,6),(0,2,3,1),(2,6,7,3),
                        (0,1,5,4),(1,3,7,5),(0,4,6,2)))
    old_quads = old_xyz.reshape(27, 8, 3)[:, faces].reshape(-1, 4, 3)
    new_quads = new_xyz.reshape(27, 8, 3)[:, faces].reshape(-1, 4, 3)
    def face_vectors(quads):
        centroids = quads.mean(axis=1)
        area = np.linalg.norm(np.cross(quads[:, 1]-quads[:, 0],
                                       quads[:, 3]-quads[:, 0]), axis=1)
        return np.c_[centroids, area]
    of = face_vectors(old_quads)
    nf = face_vectors(new_quads)
    tree = cKDTree(nf)
    distances, indices = tree.query(of)
    face_error = float(max(distances.max(), cKDTree(of).query(nf)[0].max()))
    if len(set(indices.tolist())) != len(indices):
        raise RuntimeError("Cube face pairing is not one-to-one")
    quad_corner_error = 0.
    for old_quad, new_quad in zip(old_quads, new_quads[indices]):
        d = np.linalg.norm(old_quad[:, None]-new_quad[None, :], axis=2)
        quad_rows, quad_cols = linear_sum_assignment(d)
        quad_corner_error = max(quad_corner_error, float(d[quad_rows, quad_cols].max()))
    depth_positive = bool(np.all(old_xyz[:, 2] > 0) and np.all(new_xyz[:, 2] > 0))
    visible_conflicts = None
    source_mask_disagreements = None
    if check_visibility:
        ov, oc = frozen_visibility(axis, scene["theta1_deg"], scene["theta2_deg"],
                                      scene["rvec_gt"], scene["tvec_gt"], K,
                                      scene["width"], scene["height"])
        vv, cv = frozen_visibility("z", scene["theta1_deg"], scene["theta2_deg"],
                                      q[:3], q[3:6], K, scene["width"], scene["height"])
        old_v = np.asarray(scene["visible_corners"], bool)
        old_c = np.asarray(scene["visible_centers"], bool)
        source_mask_disagreements = int(np.count_nonzero(old_v != ov) + np.count_nonzero(old_c != oc))
        visible_conflicts = int(np.count_nonzero(ov[vr] != vv[vc]) +
                                np.count_nonzero(oc[cr] != cv[cc]))
    return dict(axis=axis or "static", projection_error_px=max(v_error, c_error),
                surface_vertex_error=surface_error, depth_positive=depth_positive,
                surface_face_error=face_error,
                surface_quad_corner_error=quad_corner_error,
                visible_conflicts=visible_conflicts,
                source_mask_disagreements=source_mask_disagreements,
                symmetry_det=float(np.linalg.det(S)),
                center_error_px=c_error, corner_error_px=v_error)


def main():
    if json.loads((PHASE00 / "status.json").read_text())["state"] != "COMPLETE":
        raise RuntimeError("Phase 0 incomplete")
    truth = list(lines(TRAIN / "hidden_gt.jsonl"))
    original = np.load(INDEX, allow_pickle=False)
    if len(truth) != len(original["states"]):
        raise RuntimeError("Index and GT length differ")
    checks = []
    states = []
    for row in truth:
        scene = row["scene"]
        states.append(common_axis_state(scene)[0])
        checks.append(check_scene(scene, check_visibility=False))
    # Check visibility on a predeclared subset across all four axis classes.
    selected = []
    for axis in ("x", "y", "z", None):
        selected.extend([i for i, row in enumerate(truth) if row["scene"]["axis"] == axis][:8])
    for i in selected:
        checks[i] = check_scene(truth[i]["scene"], check_visibility=True)
    crafted = []
    for axis in ("x", "y", "z", None):
        scene = dict(next(x["scene"] for x in truth if x["scene"]["axis"] == axis))
        cases = ((45., -44.9), (-45., 45.), (31., 0.), (0., -26.)) if axis else ((0., 0.),)
        for a, b in cases:
            item = dict(scene)
            item["theta1_deg"] = a if axis else 0.
            item["theta2_deg"] = b if axis else 0.
            item["tvec_gt"] = (np.asarray(scene["tvec_gt"])+[.11, -.08, 1.3]).tolist()
            K = np.asarray(scene["K"], float).copy()
            K[0, 0] *= 1.17
            K[1, 1] *= .91
            item["K"] = K.tolist()
            checked = check_scene(item, check_visibility=True)
            crafted.append(dict(case="angle_camera_translation",
                                theta1_deg=item["theta1_deg"], theta2_deg=item["theta2_deg"],
                                rvec=item["rvec_gt"], tvec=item["tvec_gt"], K=item["K"], **checked))
        # A near-side-on view, independently of the generator's pose sampling.
        item = dict(scene)
        item["rvec_gt"] = [0., np.pi/2-.025, 0.]
        checked = check_scene(item, check_visibility=True)
        crafted.append(dict(case="near_side_view",
                            theta1_deg=item["theta1_deg"], theta2_deg=item["theta2_deg"],
                            rvec=item["rvec_gt"], tvec=item["tvec_gt"], K=item["K"], **checked))
    max_projection = max(row["projection_error_px"] for row in checks)
    max_surface = max(row["surface_vertex_error"] for row in checks)
    max_face = max(row["surface_face_error"] for row in checks)
    max_quad = max(row["surface_quad_corner_error"] for row in checks)
    conflicts = sum(row["visible_conflicts"] or 0 for row in checks)
    crafted_conflicts = sum(row["visible_conflicts"] or 0 for row in crafted)
    source_mask_disagreements = sum(row["source_mask_disagreements"] or 0 for row in checks)
    report = dict(frames=len(checks), axes={a: sum(x["axis"] == a for x in checks)
                                            for a in ("x", "y", "z", "static")},
                  max_projection_error_px=max_projection, max_surface_vertex_error=max_surface,
                  max_surface_face_error=max_face,
                  max_surface_quad_corner_error=max_quad,
                  checked_visibility_frames=len(selected), visibility_conflicts=conflicts,
                  source_mask_disagreements=source_mask_disagreements,
                  crafted_cases=len(crafted), crafted_max_projection_error_px=max(x["projection_error_px"] for x in crafted),
                  crafted_visibility_conflicts=crafted_conflicts, crafted_checks=crafted,
                  crafted_max_surface_vertex_error=max(x["surface_vertex_error"] for x in crafted),
                  crafted_max_surface_face_error=max(x["surface_face_error"] for x in crafted),
                  crafted_max_surface_quad_corner_error=max(x["surface_quad_corner_error"] for x in crafted),
                  all_surface_depth_positive=all(x["depth_positive"] for x in checks),
                  original_index_digest=digest(INDEX),
                  original_state_rows_unchanged=sum(np.array_equal(x, y) for x, y in zip(states, original["states"])),
                  checks=checks)
    write(OUT / "representation_tests.json", report)
    if (max_projection > 1e-6 or max_surface > 1e-9 or max_face > 1e-9 or max_quad > 1e-9 or conflicts or crafted_conflicts or
        report["crafted_max_projection_error_px"] > 1e-6 or
        report["crafted_max_surface_vertex_error"] > 1e-9 or
        report["crafted_max_surface_face_error"] > 1e-9 or
        report["crafted_max_surface_quad_corner_error"] > 1e-9):
        raise RuntimeError("Common axis geometry test failed")
    states = np.asarray(states, np.float64)
    for i, row in enumerate(truth):
        if row["scene"]["axis"] in ("z", None) and not np.array_equal(states[i], original["states"][i]):
            raise RuntimeError("Z/static row changed despite no axis conversion")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "index.npz", states=states,
                        features=original["features"], boxes=original["boxes"],
                        cameras=original["cameras"], keys=original["keys"])
    revised = np.load(OUT / "index.npz", allow_pickle=False)
    if not all(np.array_equal(revised[k], original[k]) for k in ("features", "boxes", "cameras", "keys")):
        raise RuntimeError("A0 changed an unrelated array")
    write(OUT / "index_contract.json", dict(original=str(INDEX), revised=str(OUT / "index.npz"),
          rows=len(states), converted_x_y=sum(x["axis"] in ("x", "y") for x in checks),
          only_states_changed=True, revised_index_digest=digest(OUT / "index.npz")))


if __name__ == "__main__":
    main()
