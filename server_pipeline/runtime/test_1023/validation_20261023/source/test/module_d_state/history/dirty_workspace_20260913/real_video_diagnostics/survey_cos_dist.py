"""10-frame cos_angle distribution for all visible facelets."""
import sys, time
sys.path.insert(0, "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy")

import cv2
import numpy as np
from ultralytics import YOLO

from core.shared.video_reader import VideoReader
from core.shared.cube_model import (
    camera_matrix, facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology, project_facelet_polygon,
    facelet_outward_normals_with_morphology,
)
from core.pipeline.observation import FrameObservation
from core.shared import refine_cube_mask, compute_unreliable_layers
from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware

video_path = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/Vedio/test_Vedio/单手.MOV"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)
MAHAL_PATH = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy/test/module_d_state/development/color_analysis/mahal_params.json"

def log(s):
    sys.stderr.write(s + "\n"); sys.stderr.flush()

log("Loading YOLO models...")
m_kp = YOLO("/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy/models/keypoint_detection/keydetection.pt")
m_seg = YOLO("/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy/models/segmentation/seg_best.pt")
log("Models loaded.")

FRAMES = [0, 40, 80, 120, 160, 200, 240, 280, 320, 360]

all_cos = []  # all cos values
all_poly = [] # paired poly_area
all_ib = []   # paired inter/bbox%

for i, fid in enumerate(FRAMES):
    log(f"[{i+1}/{len(FRAMES)}] f{fid} ...")
    cap = VideoReader(video_path)
    ret, img_bgr = cap.read(frame_position=fid)
    cap.release()
    if not ret:
        log(f"  read fail")
        continue

    H, W = img_bgr.shape[:2]
    obs = FrameObservation(frame_id=fid, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    r1 = m_kp.predict(img_bgr, conf=0.25, imgsz=640, verbose=False)[0]
    cls = r1.boxes.cls.cpu().numpy() if r1.boxes.cls is not None else np.array([])
    xywh = r1.boxes.xywh.cpu().numpy() if r1.boxes.xywh is not None else np.array([])
    cube_msk = cls == 0; cent_msk = cls == 1; corn_msk = cls == 2
    if not cube_msk.any():
        log(f"  no cube"); continue
    idx = int(np.argmax(r1.boxes.conf[cube_msk].cpu().numpy()))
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
        mask[yb:yb+hb, xb:xb+wb] = 255; obs.cube_mask = mask
    obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)

    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d, None, None,
        obs.cube_bbox, obs.image_bgr, K,
        mahal_params_path=MAHAL_PATH,
        w_center=1.0, w_corner=1.0, max_nfev=80, parallel_axes=False,
    )
    if sol['rvec'] is None:
        log(f"  pose fail"); continue

    obs.rvec = sol['rvec']; obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z'); obs.theta1_deg = sol['theta1_deg']; obs.theta2_deg = sol['theta2_deg']

    bbox_area = float(w * h)
    positions = facelet_positions_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
    uv_axes = facelet_uv_axes_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
    normals = facelet_outward_normals_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
    R_mat, _ = cv2.Rodrigues(obs.rvec)

    n_frame = 0
    for fi in range(54):
        poly_2d = project_facelet_polygon(positions[fi], uv_axes[fi, 0], uv_axes[fi, 1], obs.rvec, obs.tvec, K)
        if (poly_2d[:, 0] < 0).any() or (poly_2d[:, 0] >= W).any(): continue
        if (poly_2d[:, 1] < 0).any() or (poly_2d[:, 1] >= H).any(): continue

        poly_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [poly_2d.astype(np.int32)], 255)
        poly_area = cv2.countNonZero(poly_mask)
        if poly_area == 0: continue

        inter_mask = cv2.bitwise_and(poly_mask, obs.cube_mask)
        inter_area = cv2.countNonZero(inter_mask)

        # cos = n_cam · (-p_cam/|p_cam|): 1=front-facing, 0=edge-on, <0=back
        p_cam = R_mat @ positions[fi] + obs.tvec.reshape(3)
        n_cam = R_mat @ normals[fi]
        cos_v = float(np.dot(n_cam, -p_cam / np.linalg.norm(p_cam)))

        all_cos.append(cos_v)
        all_poly.append(poly_area)
        all_ib.append(100.0 * inter_area / bbox_area)
        n_frame += 1

    log(f"  {n_frame} facelets")

log(f"\nTotal: {len(all_cos)} facelet observations")

# ── Plot ──
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out_dir = "/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception copy/test_Vedio"

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# 1) cos histogram
ax = axes[0, 0]
ax.hist(all_cos, bins=40, color="steelblue", edgecolor="white", alpha=0.85)
ax.axvline(0, color="red", ls="--", lw=1, label="cos=0 (edge-on)")
ax.axvline(0.5, color="orange", ls="--", lw=1, label="cos=0.5")
ax.set_xlabel("cos(facelet_normal, view_direction)")
ax.set_ylabel("count")
ax.set_title(f"cos_angle distribution ({len(all_cos)} facelets × {len(FRAMES)} frames)")
ax.legend()

# 2) poly_area vs cos
ax = axes[0, 1]
ax.scatter(all_cos, all_poly, s=4, alpha=0.4, c="steelblue")
ax.axvline(0, color="red", ls="--", lw=1)
ax.axvline(0.5, color="orange", ls="--", lw=1)
ax.set_xlabel("cos")
ax.set_ylabel("poly_area (px)")
ax.set_title("poly_area vs cos")

# 3) inter/bbox% vs cos
ax = axes[1, 0]
ax.scatter(all_cos, all_ib, s=4, alpha=0.4, c="darkgreen")
ax.axvline(0, color="red", ls="--", lw=1)
ax.axvline(0.5, color="orange", ls="--", lw=1)
ax.set_xlabel("cos")
ax.set_ylabel("inter / bbox (%)")
ax.set_title("inter/bbox% vs cos")

# 4) inter/bbox% vs poly_area
ax = axes[1, 1]
sc = ax.scatter(all_poly, all_ib, s=4, alpha=0.4, c=all_cos, cmap="RdYlGn", vmin=-1, vmax=1)
ax.set_xlabel("poly_area (px)")
ax.set_ylabel("inter / bbox (%)")
ax.set_title("inter/bbox% vs poly_area (colored by cos)")
plt.colorbar(sc, ax=ax, label="cos")

plt.tight_layout()
fig_path = f"{out_dir}/cos_distribution.png"
fig.savefig(fig_path, dpi=150)
log(f"Saved: {fig_path}")

# Print summary stats by cos bins
bins = [(-2, 0, "back-facing"), (0, 0.3, "near-edge"), (0.3, 0.6, "oblique"), (0.6, 1.0, "front-facing")]
print()
for lo, hi, label in bins:
    mask = (np.array(all_cos) >= lo) & (np.array(all_cos) < hi)
    n = mask.sum()
    if n > 0:
        cos_arr = np.array(all_cos)[mask]
        poly_arr = np.array(all_poly)[mask]
        ib_arr = np.array(all_ib)[mask]
        print(f"  {label:>15}  cos∈[{lo},{hi})  n={n:>4}  "
              f"cos={cos_arr.mean():.2f}  poly={poly_arr.mean():.0f}({np.median(poly_arr):.0f})  "
              f"ib%={ib_arr.mean():.1f}({np.median(ib_arr):.1f})")
