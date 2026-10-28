"""Sample 5 frames, collect poly_area + inter/bbox for all visible facelets."""
import sys, time, json
sys.path.insert(0, "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy")

import cv2
import numpy as np
from ultralytics import YOLO

from core.shared.video_reader import VideoReader
from core.shared.cube_model import (
    camera_matrix, facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology, project_facelet_polygon,
    FACELET_TO_FACE, facelet_outward_normals_with_morphology,
)
from core.pipeline.observation import FrameObservation
from core.shared import refine_cube_mask, compute_unreliable_layers
from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware
from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer

video_path = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/Vedio/test_Vedio/单手.MOV"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)
MAHAL_PATH = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy/test/module_d_state/development/color_analysis/mahal_params.json"

def log(s):
    sys.stderr.write(s + "\n"); sys.stderr.flush()

log("Loading YOLO models...")
m_kp = YOLO("/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy/models/keypoint_detection/keydetection.pt")
m_seg = YOLO("/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy/models/segmentation/seg_best.pt")
log("Models loaded.")

SAMPLE_FRAMES = [0, 90, 180, 270, 360]


def run_pipeline(frame_id, img_bgr):
    H, W = img_bgr.shape[:2]
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    t0 = time.perf_counter()
    r1 = m_kp.predict(img_bgr, conf=0.25, imgsz=640, verbose=False)[0]
    t_det = time.perf_counter() - t0

    boxes = r1.boxes
    cls = boxes.cls.cpu().numpy() if boxes.cls is not None else np.array([])
    xywh = boxes.xywh.cpu().numpy() if boxes.xywh is not None else np.array([])
    cube_msk = cls == 0; cent_msk = cls == 1; corn_msk = cls == 2
    if not cube_msk.any():
        return None, {"det": t_det}
    idx = int(np.argmax(boxes.conf[cube_msk].cpu().numpy()))
    x, y, w, h = xywh[cube_msk][idx]
    obs.cube_bbox = (int(x - w/2), int(y - h/2), int(w), int(h))
    obs.centers_2d = xywh[cent_msk][:, :2].astype(np.float64).reshape(-1, 2) if cent_msk.any() else np.empty((0, 2))
    obs.corners_2d = xywh[corn_msk][:, :2].astype(np.float64).reshape(-1, 2) if corn_msk.any() else np.empty((0, 2))

    t0 = time.perf_counter()
    r2 = m_seg.predict(img_bgr, conf=0.25, imgsz=640, verbose=False)[0]
    t_seg = time.perf_counter() - t0

    if r2.masks is not None and len(r2.masks.xy) > 0:
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [r2.masks.xy[0].astype(np.int32)], 255)
        obs.cube_mask = mask
    else:
        xb, yb, wb, hb = obs.cube_bbox
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb+hb, xb:xb+wb] = 255
        obs.cube_mask = mask

    t0 = time.perf_counter()
    obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)
    t_ref = time.perf_counter() - t0

    t0 = time.perf_counter()
    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d, None, None,
        obs.cube_bbox, obs.image_bgr, K,
        mahal_params_path=MAHAL_PATH,
        w_center=1.0, w_corner=1.0, max_nfev=80, parallel_axes=False,
    )
    t_pose = time.perf_counter() - t0
    if sol['rvec'] is None:
        return None, {"det": t_det, "seg": t_seg, "ref": t_ref, "pose": t_pose}

    obs.rvec = sol['rvec']; obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z'); obs.theta1_deg = sol['theta1_deg']; obs.theta2_deg = sol['theta2_deg']
    obs.unreliable_layers = compute_unreliable_layers(obs.axis, obs.rvec, obs.tvec, K, obs.corners_2d)

    t0 = time.perf_counter()
    synthesizer = BitboardSynthesizer(K)
    synthesizer.process(obs)
    t_bb = time.perf_counter() - t0

    return obs, {"det": t_det, "seg": t_seg, "ref": t_ref, "pose": t_pose, "bb": t_bb}


all_rows = []
for i, fid in enumerate(SAMPLE_FRAMES):
    log(f"[{i+1}/{len(SAMPLE_FRAMES)}] Reading frame {fid}...")
    cap = VideoReader(video_path)
    ret, img_bgr = cap.read(frame_position=fid)
    cap.release()
    if not ret:
        log(f"  f{fid}: read failed")
        continue

    result = run_pipeline(fid, img_bgr)
    if result is None or result[0] is None:
        log(f"  f{fid}: pipeline failed")
        continue

    obs, t = result
    xb, yb, wb, hb = obs.cube_bbox
    bbox_area = float(wb * hb)
    clr = obs.colors_array
    positions = facelet_positions_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
    uv_axes = facelet_uv_axes_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
    normals = facelet_outward_normals_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
    R_mat, _ = cv2.Rodrigues(obs.rvec)
    n_cam_all = (R_mat @ normals.T).T

    n_vis = 0
    for fi in range(54):
        poly_2d = project_facelet_polygon(positions[fi], uv_axes[fi, 0], uv_axes[fi, 1], obs.rvec, obs.tvec, K)
        if (poly_2d[:, 0] < 0).any() or (poly_2d[:, 0] >= img_bgr.shape[1]).any(): continue
        if (poly_2d[:, 1] < 0).any() or (poly_2d[:, 1] >= img_bgr.shape[0]).any(): continue
        poly_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
        cv2.fillPoly(poly_mask, [poly_2d.astype(np.int32)], 255)
        poly_area = cv2.countNonZero(poly_mask)
        if poly_area == 0: continue
        inter_mask = cv2.bitwise_and(poly_mask, obs.cube_mask)
        inter_area = cv2.countNonZero(inter_mask)
        p_cam = R_mat @ positions[fi] + obs.tvec.reshape(3)
        n_cam = n_cam_all[fi]
        cos_angle = float(np.dot(n_cam, p_cam / np.linalg.norm(p_cam)))
        angle_deg = float(np.degrees(np.arccos(np.clip(-cos_angle, 0, 1))))
        all_rows.append({
            'frame': fid, 'facelet': fi, 'face': FACELET_TO_FACE[fi],
            'module_d': clr[fi] if clr is not None else -1,
            'poly_area': poly_area, 'inter_area': inter_area,
            'inter_bbox_pct': 100.0 * inter_area / bbox_area,
            'inter_poly_pct': 100.0 * inter_area / poly_area,
            'cos_angle': -cos_angle, 'angle_deg': angle_deg,
        })
        n_vis += 1

    log(f"  f{fid}: {n_vis} facelets | det={t['det']:.1f}s seg={t['seg']:.1f}s pose={t['pose']:.1f}s bb={t['bb']:.1f}s")

# ── Summary ──
print(f"\n{'FL':>4} {'Face':>5} {'n':>4} {'poly_avg':>8} {'poly_med':>8} {'ib%_avg':>7} {'ib%_med':>7} {'ang_avg':>7} {'ang_med':>7} {'cos_avg':>7}")
print("-" * 82)
by_facelet = {}
for r in all_rows:
    by_facelet.setdefault(r['facelet'], []).append(r)
for fi in sorted(by_facelet.keys()):
    rows = by_facelet[fi]
    p = [r['poly_area'] for r in rows]; ib = [r['inter_bbox_pct'] for r in rows]
    a = [r['angle_deg'] for r in rows]; c = [r['cos_angle'] for r in rows]
    print(f"{fi:>4} {rows[0]['face']:>5} {len(rows):>4} "
          f"{np.mean(p):>8.0f} {np.median(p):>8.0f} "
          f"{np.mean(ib):>7.1f} {np.median(ib):>7.1f} "
          f"{np.mean(a):>7.1f} {np.median(a):>7.1f} "
          f"{np.mean(c):>7.3f}")

out_path = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy/test_Vedio/facelet_5f_metrics.json"
with open(out_path, 'w') as f:
    json.dump(all_rows, f, indent=2, default=float)
log(f"\nSaved: {out_path}  ({len(all_rows)} rows)")
