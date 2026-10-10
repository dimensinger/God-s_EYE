"""诊断 frame 1500：全部 54 面元的 eff_nz 和 cull 原因"""
import sys
from pathlib import Path
import cv2, numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

np.random.seed(42)
import torch; torch.manual_seed(42)

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_pnp import solve_pose_v1, line_angle_bucket
from core.module_d_state.bitboard_synthesizer import (
    FACELET_TO_FACE, FACE_NORMALS, VISIBILITY_NZ_THRESHOLD,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon,
)
from core.shared import camera_matrix, refine_cube_mask

KPM = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEGM = PROJECT_ROOT / "models/segmentation/seg_best.pt"
VID = PROJECT_ROOT / "test/label_color.MOV"

cap = cv2.VideoCapture(str(VID))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

det = YOLODetector(str(KPM), conf_threshold=0.25, device="mps")
seg = YOLOCubeSegmenter(str(SEGM), conf_threshold=0.25, device="mps")

frame_idx = 1500
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
ret, img_bgr = cap.read()
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
obs = FrameObservation(frame_id=frame_idx, image_bgr=img_bgr, image_gray=img_gray)

det.process(obs)
seg.process(obs)
obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)

# Hough+PnP
gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
edges = cv2.Canny(masked_gray, 40, 140)
inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
edges[inner == 0] = 0
xb, yb, wb, hb = obs.cube_bbox
min_len = max(20, int(min(wb, hb) * 1.0 / 8))
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=25,
                        minLineLength=min_len, maxLineGap=12)
if lines is None:
    hsegs = np.empty((0, 4), dtype=np.int32)
    hbuck = np.array([], dtype=np.int32)
else:
    hsegs = lines.reshape(-1, 4)
    hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32)

sol = solve_pose_v1(obs.centers_2d, obs.corners_2d,
    hsegs.astype(np.float64) if len(hsegs) > 0 else None,
    hbuck if len(hbuck) > 0 else None,
    obs.cube_bbox, K, n_candidates=200, top_k=12, max_nfev=100,
    w_center=0.5, w_corner=1.0, w_bbox=0.5)

rvec, tvec = sol['rvec'], sol['tvec']
theta1, theta2 = sol['theta1_deg'], sol['theta2_deg']

R_mat, _ = cv2.Rodrigues(rvec)
positions = facelet_positions_with_morphology('z', theta1, theta2)
uv_axes = facelet_uv_axes_with_morphology('z', theta1, theta2)

print(f"Frame 1500  theta=({theta1:.2f}, {theta2:.2f})")
print(f"VISIBILITY_NZ_THRESHOLD = {VISIBILITY_NZ_THRESHOLD}")
print()
print(f"{'ID':>4s} {'face':>5s} {'n_cam[2]':>9s} {'eff_nz':>8s} {'pass?':>6s} {'原因':>45s}")
print("-" * 90)

targets = {0, 1, 3, 4, 6, 7, 25, 26}

for i in range(54):
    face = FACELET_TO_FACE[i]
    n_cam = R_mat @ FACE_NORMALS[face]
    p_cam = R_mat @ positions[i] + tvec.reshape(3)
    v_dir = -p_cam / np.linalg.norm(p_cam)
    eff_nz = float(np.dot(n_cam, v_dir))
    passes = eff_nz > VISIBILITY_NZ_THRESHOLD

    reason = ""
    if not passes:
        reason = f"eff_nz={eff_nz:+.4f} <= {VISIBILITY_NZ_THRESHOLD}"
    else:
        poly = project_facelet_polygon(positions[i], uv_axes[i, 0], uv_axes[i, 1], rvec, tvec, K)
        if poly is not None:
            pm = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(pm, [np.int32(poly)], 255)
            poly_area = cv2.countNonZero(pm)
            inter = cv2.bitwise_and(pm, obs.cube_mask)
            mask_px = cv2.countNonZero(inter)
            if poly_area > 0 and mask_px < 0.15 * poly_area:
                reason = f"mask∩={mask_px} < 15%×{poly_area}"
            else:
                reason = f"OK p={poly_area} ∩={mask_px}"
        else:
            reason = "poly projection failed"

    marker = " ←←" if i in targets else ""
    print(f"{i:4d} {face:>5s} {n_cam[2]:+9.4f} {eff_nz:+8.4f} {'YES' if passes else 'NO':>6s} {reason:>45s}{marker}")

cap.release()
