"""Diagnose why facelets 9,13,11 are classified as Red not Orange on frame 90."""
import sys
sys.path.insert(0, "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy")

import cv2
import numpy as np
from ultralytics import YOLO

from core.shared.video_reader import VideoReader
from core.shared.cube_model import (
    camera_matrix, facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology, project_facelet_polygon, FACELET_TO_FACE,
)
from core.pipeline.observation import FrameObservation
from core.shared import refine_cube_mask
from core.module_c_pose.geometry_pnp import line_angle_bucket
from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware
from core.module_d_state.classifier_red_orange import RedOrangeClassifier

video_path = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/Vedio/test_Vedio/单手.MOV"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)

m_kp  = YOLO("/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy/models/keypoint_detection/keydetection.pt")
m_seg = YOLO("/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy/models/segmentation/seg_best.pt")

# Read frame 90
cap = VideoReader(video_path)
ret, img_bgr = cap.read(frame_position=90)
cap.release()
H, W = img_bgr.shape[:2]

# Pipeline A→B→C (same as before, abbreviated)
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
obs = FrameObservation(frame_id=90, image_bgr=img_bgr, image_gray=img_gray)

r1 = m_kp.predict(img_bgr, conf=0.25, imgsz=640, verbose=False)[0]
boxes = r1.boxes
cls = boxes.cls.cpu().numpy()
xywh = boxes.xywh.cpu().numpy()
cube_msk = cls == 0
cent_msk = cls == 1
corn_msk = cls == 2
if cube_msk.any():
    idx = int(np.argmax(boxes.conf[cube_msk].cpu().numpy()))
    x, y, w, h = xywh[cube_msk][idx]
    obs.cube_bbox = (int(x - w/2), int(y - h/2), int(w), int(h))
obs.centers_2d = xywh[cent_msk][:, :2].astype(np.float64).reshape(-1, 2) if cent_msk.any() else np.empty((0, 2))
obs.corners_2d = xywh[corn_msk][:, :2].astype(np.float64).reshape(-1, 2) if corn_msk.any() else np.empty((0, 2))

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

xb, yb, wb, hb = obs.cube_bbox
gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
edges = cv2.Canny(masked_gray, 40, 140)
inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
edges[inner == 0] = 0
min_len = max(20, int(min(wb, hb) * 1.0 / 8))
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25, minLineLength=min_len, maxLineGap=12)
hsegs = lines.reshape(-1, 4) if lines is not None else np.empty((0, 4), dtype=np.int32)
hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32) if len(hsegs) > 0 else np.array([], dtype=np.int32)

sol = solve_pose_color_aware(
    obs.centers_2d, obs.corners_2d,
    hsegs.astype(np.float64) if len(hsegs) > 0 else None,
    hbuck if len(hbuck) > 0 else None,
    obs.cube_bbox, obs.image_bgr, K,
    mahal_params_path="", max_nfev=80, rvec0=None, tvec0=None,
)
obs.rvec = sol['rvec']
obs.tvec = sol['tvec']
obs.axis = sol.get('axis', 'z')
obs.theta1_deg = sol['theta1_deg']
obs.theta2_deg = sol['theta2_deg']

# Project facelets 9, 13, 11 and classify every pixel
axis = obs.axis
theta1 = obs.theta1_deg
theta2 = obs.theta2_deg
positions = facelet_positions_with_morphology(axis, theta1, theta2)
uv_axes = facelet_uv_axes_with_morphology(axis, theta1, theta2)

clf = RedOrangeClassifier()

print("=== Per-Pixel R/O Classification for Facelets 9, 13, 11 ===\n")

for fi in [9, 13, 11]:
    poly_2d = project_facelet_polygon(
        positions[fi], uv_axes[fi, 0], uv_axes[fi, 1],
        obs.rvec, obs.tvec, K,
    )
    fmask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(fmask, [poly_2d.astype(np.int32)], 255)
    fmask = cv2.bitwise_and(fmask, obs.cube_mask)
    fmask = cv2.erode(fmask, np.ones((3, 3), np.uint8))

    ys, xs = np.where(fmask > 0)
    n = len(ys)
    print(f"--- Facelet {fi} (face={FACELET_TO_FACE[fi]}), n_pixels={n} ---")

    if n == 0:
        print("  (no pixels)\n")
        continue

    bgr_vals = img_bgr[ys, xs]
    rgb_vals = bgr_vals[:, ::-1]

    r_votes = 0
    o_votes = 0
    fb_count = 0
    ab_diffs = []
    L_vals = []

    for j in range(min(n, 5000)):  # cap for speed
        res = clf.classify(bgr_vals[j])
        ab_diffs.append(res["ab_diff"])
        L_vals.append(res["L_star"])
        if res["label"] == "R":
            r_votes += 1
        elif res["label"] == "O":
            o_votes += 1
        if res["fallback"]:
            fb_count += 1

    ab_diffs = np.array(ab_diffs)
    L_vals = np.array(L_vals)

    print(f"  Pixel RGB stats:")
    print(f"    R: mean={rgb_vals[:,0].mean():.0f} med={np.median(rgb_vals[:,0]):.0f}  p5={np.percentile(rgb_vals[:,0],5):.0f}  p95={np.percentile(rgb_vals[:,0],95):.0f}")
    print(f"    G: mean={rgb_vals[:,1].mean():.0f} med={np.median(rgb_vals[:,1]):.0f}  p5={np.percentile(rgb_vals[:,1],5):.0f}  p95={np.percentile(rgb_vals[:,1],95):.0f}")
    print(f"    B: mean={rgb_vals[:,2].mean():.0f} med={np.median(rgb_vals[:,2]):.0f}  p5={np.percentile(rgb_vals[:,2],5):.0f}  p95={np.percentile(rgb_vals[:,2],95):.0f}")
    print(f"  Classifier:")
    print(f"    a*−b*: mean={ab_diffs.mean():.1f} med={np.median(ab_diffs):.1f}  p5={np.percentile(ab_diffs,5):.1f}  p95={np.percentile(ab_diffs,95):.1f}")
    print(f"    L*:    mean={L_vals.mean():.1f} med={np.median(L_vals):.1f}  p5={np.percentile(L_vals,5):.1f}  p95={np.percentile(L_vals,95):.1f}")
    print(f"    R votes={r_votes}, O votes={o_votes}, fallback={fb_count} ({100*fb_count/(r_votes+o_votes):.0f}%)")
    print(f"    Result: {'R' if r_votes > o_votes else 'O'} (R ratio={r_votes/(r_votes+o_votes):.2f})")
    print()

# Also show the WCA reference Lab values for comparison
print("=== WCA Reference (for comparison) ===")
wca_bgr = {
    "Red":    np.array([42.0, 45.0, 207.0]),
    "Orange": np.array([33.0, 84.0, 255.0]),
}
for name, bgr in wca_bgr.items():
    L, a, b = clf._bgr_to_lab(bgr)
    print(f"  {name}: BGR={bgr.astype(int).tolist()} → L*={L:.1f} a*={a:.1f} b*={b:.1f} a*−b*={a-b:.1f}")
