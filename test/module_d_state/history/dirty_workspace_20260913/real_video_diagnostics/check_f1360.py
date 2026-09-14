"""Quick check: frame 1360, facelets 10-15 RGB."""
import sys
sys.path.insert(0, "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception")

import cv2
import numpy as np
from ultralytics import YOLO

from core.shared.cube_model import (
    camera_matrix, facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology, project_facelet_polygon, FACELET_TO_FACE,
)
from core.pipeline.observation import FrameObservation
from core.shared import refine_cube_mask, compute_unreliable_layers
from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware
from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer

video_path = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/Vedio/test_Vedio/单手.MOV"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)
MAHAL_PATH = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/test/module_d_state/development/color_analysis/mahal_params.json"

m_kp = YOLO("/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/models/keypoint_detection/keydetection.pt")
m_seg = YOLO("/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/models/segmentation/seg_best.pt")

FID = 1360
FACELETS = [10, 11, 12, 13, 14, 15]

cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_POS_FRAMES, FID)
ret, img_bgr = cap.read()
cap.release()
H, W = img_bgr.shape[:2]

obs = FrameObservation(frame_id=FID, image_bgr=img_bgr,
                       image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

# A
r1 = m_kp.predict(img_bgr, conf=0.25, imgsz=640, verbose=False)[0]
boxes = r1.boxes
cls = boxes.cls.cpu().numpy() if boxes.cls is not None else np.array([])
xywh = boxes.xywh.cpu().numpy() if boxes.xywh is not None else np.array([])
cube_msk = cls == 0; cent_msk = cls == 1; corn_msk = cls == 2
if not cube_msk.any():
    print("No cube!"); sys.exit(1)
idx = int(np.argmax(boxes.conf[cube_msk].cpu().numpy()))
x, y, w, h = xywh[cube_msk][idx]
obs.cube_bbox = (int(x - w/2), int(y - h/2), int(w), int(h))
obs.centers_2d = xywh[cent_msk][:, :2].astype(np.float64).reshape(-1, 2) if cent_msk.any() else np.empty((0, 2))
obs.corners_2d = xywh[corn_msk][:, :2].astype(np.float64).reshape(-1, 2) if corn_msk.any() else np.empty((0, 2))

# B
r2 = m_seg.predict(img_bgr, conf=0.25, imgsz=640, verbose=False)[0]
if r2.masks is not None and len(r2.masks.xy) > 0:
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [r2.masks.xy[0].astype(np.int32)], 255)
    obs.cube_mask = mask
else:
    xb, yb, wb, hb = obs.cube_bbox
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[yb:yb+hb, xb:xb+wb] = 255
    obs.cube_mask = mask
obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)

# C
sol = solve_pose_color_aware(
    obs.centers_2d, obs.corners_2d, None, None,
    obs.cube_bbox, obs.image_bgr, K,
    mahal_params_path=MAHAL_PATH,
    w_center=1.0, w_corner=1.0, max_nfev=80, parallel_axes=False,
)
if sol['rvec'] is None:
    print("Pose fail!"); sys.exit(1)
obs.rvec = sol['rvec']; obs.tvec = sol['tvec']
obs.axis = sol.get('axis', 'z')
obs.theta1_deg = sol['theta1_deg']
obs.theta2_deg = sol['theta2_deg']
obs.unreliable_layers = compute_unreliable_layers(
    obs.axis, obs.rvec, obs.tvec, K, obs.corners_2d)

# D
synthesizer = BitboardSynthesizer(K)
synthesizer.process(obs)

xb, yb, wb, hb = obs.cube_bbox
bbox_area = float(wb * hb)
clr = obs.colors_array

positions = facelet_positions_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
uv_axes = facelet_uv_axes_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
R_mat, _ = cv2.Rodrigues(obs.rvec)

print(f"\nFrame {FID}  axis={obs.axis}  θ1={obs.theta1_deg:.1f}°  θ2={obs.theta2_deg:.1f}°")
print(f"max_theta={max(abs(obs.theta1_deg), abs(obs.theta2_deg)):.1f}°  (threshold=12°)")
print(f"bbox={obs.cube_bbox}  area={bbox_area:.0f}")
print(f"\n{'FL':>4} {'Face':>5} {'ModuleD':>7} {'poly':>7} {'inter':>7} {'i/poly':>7} {'i/bbox':>7} {'erode':>7} {'R':>6} {'G':>6} {'B':>6}")
print("-" * 85)

for fi in FACELETS:
    poly_2d = project_facelet_polygon(
        positions[fi], uv_axes[fi, 0], uv_axes[fi, 1],
        obs.rvec, obs.tvec, K,
    )
    poly_mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(poly_mask, [poly_2d.astype(np.int32)], 255)
    poly_area = cv2.countNonZero(poly_mask)

    inter_mask = cv2.bitwise_and(poly_mask, obs.cube_mask)
    inter_area = cv2.countNonZero(inter_mask)

    eroded = cv2.erode(inter_mask, np.ones((3, 3), np.uint8))
    n_erode = cv2.countNonZero(eroded)

    ip_ratio = inter_area / poly_area if poly_area > 0 else 0
    ib_ratio = inter_area / bbox_area if bbox_area > 0 else 0

    if n_erode > 0:
        ys, xs = np.where(eroded > 0)
        bgr_vals = img_bgr[ys, xs]
        rgb_vals = bgr_vals[:, ::-1]
        ravg = rgb_vals[:, 0].mean()
        gavg = rgb_vals[:, 1].mean()
        bavg = rgb_vals[:, 2].mean()
    else:
        ravg = gavg = bavg = 0.0

    face = FACELET_TO_FACE[fi]
    flags = ""
    if ip_ratio < 0.15:
        flags += " LOW_IP"
    if ib_ratio < 0.01:
        flags += " LOW_IB"
    if n_erode < 5:
        flags += " NO_PX"

    print(f"  {fi:>4} {face:>5} {clr[fi]:>7} {poly_area:>7} {inter_area:>7} {ip_ratio:>6.0%} {ib_ratio:>6.0%} {n_erode:>7} {ravg:>6.0f} {gavg:>6.0f} {bavg:>6.0f}{flags}")
