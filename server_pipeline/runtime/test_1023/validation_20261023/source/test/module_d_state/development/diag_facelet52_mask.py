"""诊断 facelet 52：原始 seg mask vs refine 后 mask 在该面元区域的覆盖"""
import sys
from pathlib import Path
import cv2, numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_pnp import solve_pose_v1, line_angle_bucket
from core.shared import (camera_matrix, refine_cube_mask, facelet_positions_with_morphology,
                        facelet_uv_axes_with_morphology, project_facelet_polygon)
from core.module_d_state.bitboard_synthesizer import FACELET_TO_FACE, FACE_NORMALS, VISIBILITY_NZ_THRESHOLD

KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
VIDEO_PATH = PROJECT_ROOT / "test/label_color.MOV"

cap = cv2.VideoCapture(str(VIDEO_PATH))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")

frame_idx = 2400
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
ret, img_bgr = cap.read()
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
obs = FrameObservation(frame_id=frame_idx, image_bgr=img_bgr, image_gray=img_gray)

detector.process(obs)
segmenter.process(obs)
raw_seg_mask = obs.cube_mask.copy()
print(f"raw_seg_mask nonzero: {cv2.countNonZero(raw_seg_mask)}")

obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)
refined_mask = obs.cube_mask
print(f"refined_mask nonzero: {cv2.countNonZero(refined_mask)}")

# Hough + PnP
gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
masked_gray = np.where(refined_mask > 0, gray, 0).astype(np.uint8)
edges = cv2.Canny(masked_gray, 40, 140)
inner = cv2.erode(refined_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
edges[inner == 0] = 0
x, y, wb, hb = obs.cube_bbox
min_len = max(20, int(min(wb, hb) * 1.0 / 8))
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=25,
                        minLineLength=min_len, maxLineGap=12)
if lines is None:
    hough_segs = np.empty((0, 4), dtype=np.int32)
    hough_buckets = np.array([], dtype=np.int32)
else:
    hough_segs = lines.reshape(-1, 4)
    hough_buckets = np.array([line_angle_bucket(s.astype(np.float64)) for s in hough_segs], dtype=np.int32)

sol = solve_pose_v1(
    obs.centers_2d, obs.corners_2d,
    hough_segs.astype(np.float64) if len(hough_segs) > 0 else None,
    hough_buckets if len(hough_buckets) > 0 else None,
    obs.cube_bbox, K,
    n_candidates=200, top_k=12, max_nfev=100,
    w_center=0.5, w_corner=1.0, w_bbox=0.5,
)

rvec, tvec = sol['rvec'], sol['tvec']
theta1, theta2 = sol['theta1_deg'], sol['theta2_deg']
print(f"theta=({theta1:.2f}, {theta2:.2f})")

R_mat, _ = cv2.Rodrigues(rvec)
positions = facelet_positions_with_morphology('z', theta1, theta2)
uv_axes = facelet_uv_axes_with_morphology('z', theta1, theta2)

# ======== 面元 52 详细信息 ========
i = 52
face = FACELET_TO_FACE[i]
n_cam = R_mat @ FACE_NORMALS[face]
p_cam = R_mat @ positions[i] + tvec.reshape(3)
v_dir = -p_cam / np.linalg.norm(p_cam)
eff_nz = float(np.dot(n_cam, v_dir))
print(f"\nfacelet 52: face={face}, n_cam[2]={n_cam[2]:+.4f}, eff_nz={eff_nz:+.4f}")
print(f"  p_cam = {p_cam}")

poly = project_facelet_polygon(positions[i], uv_axes[i,0], uv_axes[i,1], rvec, tvec, K)
if poly is not None:
    h, w = img_bgr.shape[:2]
    pm = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(pm, [np.int32(poly)], 255)
    poly_area = cv2.countNonZero(pm)
    raw_in = cv2.countNonZero(cv2.bitwise_and(pm, raw_seg_mask))
    ref_in = cv2.countNonZero(cv2.bitwise_and(pm, refined_mask))
    print(f"  poly_area = {poly_area} px")
    print(f"  raw_seg ∩ poly = {raw_in} px ({100*raw_in/poly_area:.1f}%)")
    print(f"  refined ∩ poly = {ref_in} px ({100*ref_in/poly_area:.1f}%)")

# ======== B 面所有面元 ========
print(f"\n{'ID':>4s} {'face':>5s} {'eff_nz':>8s} {'poly':>6s} {'raw':>6s} {'raw%':>6s} {'ref':>6s} {'ref%':>6s}")
print("-" * 65)
for i in range(45, 54):
    poly = project_facelet_polygon(positions[i], uv_axes[i,0], uv_axes[i,1], rvec, tvec, K)
    if poly is not None:
        pm = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(pm, [np.int32(poly)], 255)
        poly_area = cv2.countNonZero(pm)
        raw_in = cv2.countNonZero(cv2.bitwise_and(pm, raw_seg_mask))
        ref_in = cv2.countNonZero(cv2.bitwise_and(pm, refined_mask))
        p_cam_i = R_mat @ positions[i] + tvec.reshape(3)
        enz = float(np.dot(R_mat @ FACE_NORMALS[FACELET_TO_FACE[i]], -p_cam_i / np.linalg.norm(p_cam_i)))
        raw_pct = 100*raw_in/max(1,poly_area)
        ref_pct = 100*ref_in/max(1,poly_area)
        print(f"{i:4d} {FACELET_TO_FACE[i]:>5s} {enz:+8.4f} {poly_area:6d} {raw_in:6d} {raw_pct:5.0f}% {ref_in:6d} {ref_pct:5.0f}%")

# diff 整体
diff = cv2.subtract(refined_mask, raw_seg_mask)
diff_px = cv2.countNonZero(diff)
print(f"\nrefined - raw diff 总像素: {diff_px}")

# diff 在 B 面整体区域
b_face_mask = np.zeros((H, W), dtype=np.uint8)
for i in range(45, 54):
    poly = project_facelet_polygon(positions[i], uv_axes[i,0], uv_axes[i,1], rvec, tvec, K)
    if poly is not None:
        cv2.fillPoly(b_face_mask, [np.int32(poly)], 255)
diff_in_b = cv2.countNonZero(cv2.bitwise_and(diff, b_face_mask))
print(f"diff 在 B 面区域: {diff_in_b} px")

cap.release()
