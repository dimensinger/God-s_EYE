"""对比 U面(0-8) vs R面(9-17) 的法向量和投影面积"""
import sys
from pathlib import Path
import cv2, numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

np.random.seed(42)
try:
    import torch
    torch.manual_seed(42)
except ImportError:
    pass

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_pnp import solve_pose_v1, line_angle_bucket
from core.module_d_state.bitboard_synthesizer import (
    FACE_NORMALS, FACELET_TO_FACE,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon, VISIBILITY_NZ_THRESHOLD,
)
from core.shared import camera_matrix, refine_cube_mask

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

obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)

# 复制 e2e test 的 Hough 提取
CANNY_LOW, CANNY_HIGH = 40, 140
HOUGH_THRESH, HOUGH_MAX_GAP = 25, 12
MIN_LINE_FRAC = 1.0 / 8

refined = obs.cube_mask
gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
masked_gray = np.where(refined > 0, gray, 0).astype(np.uint8)
edges = cv2.Canny(masked_gray, CANNY_LOW, CANNY_HIGH)
inner = cv2.erode(refined, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
edges[inner == 0] = 0
x, y, w_box, h_box = obs.cube_bbox
min_len = max(20, int(min(w_box, h_box) * MIN_LINE_FRAC))
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=HOUGH_THRESH,
                        minLineLength=min_len, maxLineGap=HOUGH_MAX_GAP)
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

rvec = sol['rvec']
tvec = sol['tvec']
theta1 = sol['theta1_deg']
theta2 = sol['theta2_deg']
print(f"theta=({theta1:.2f}, {theta2:.2f})")

R_mat, _ = cv2.Rodrigues(rvec)
positions = facelet_positions_with_morphology('z', theta1, theta2)
uv_axes = facelet_uv_axes_with_morphology('z', theta1, theta2)

# ================================================================
# 各面法线
# ================================================================
print()
print("=" * 85)
print(f"各面法线 (阈值 VISIBILITY_NZ_THRESHOLD = {VISIBILITY_NZ_THRESHOLD})")
print("=" * 85)
face_names = ['U', 'R', 'F', 'D', 'L', 'B']
for fi_str, fn in FACE_NORMALS.items():
    n_cam = R_mat @ fn
    nz = float(n_cam[2])
    visible = nz < -VISIBILITY_NZ_THRESHOLD
    off_normal = np.degrees(np.arccos(np.clip(abs(nz), 0, 1)))
    status = "VISIBLE" if visible else ("culled" if nz < 0 else "HIDDEN")
    print(f"  face {fi_str}: n_body={fn}  n_cam_z={nz:+.4f}  off-normal={off_normal:.1f}deg  [{status}]")

# ================================================================
# U面 vs R面 facelet 投影面积对比
# ================================================================
print()
print("=" * 85)
print(f"{'facelet ID':>10s} {'face':>5s} {'n_cam_z':>9s} {'通过?':>6s} {'proj面积(px²)':>14s} {'cube_mask∩':>10s}")
print("-" * 85)

for face_range, face_label in [(range(0, 9), 'U'), (range(9, 18), 'R')]:
    face_nz = float((R_mat @ FACE_NORMALS[face_label])[2])
    for i in face_range:
        poly = project_facelet_polygon(positions[i], uv_axes[i, 0], uv_axes[i, 1], rvec, tvec, K)
        if poly is None:
            proj_area = 0
            mask_px = 0
        else:
            proj_area = cv2.contourArea(np.float32(poly))
            h, w = img_bgr.shape[:2]
            pm = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(pm, [np.int32(poly)], 255)
            if obs.cube_mask is not None:
                inter = cv2.bitwise_and(pm, obs.cube_mask)
                mask_px = cv2.countNonZero(inter)
            else:
                mask_px = 0
        passed = "YES" if face_nz < -VISIBILITY_NZ_THRESHOLD else "NO"
        marker = " ← 被 cull" if face_nz < 0 and face_nz >= -VISIBILITY_NZ_THRESHOLD else ""
        print(f"{i:10d} {face_label:>5s} {face_nz:+9.4f} {passed:>6s} {proj_area:14.1f} {mask_px:10d}{marker}")

# ================================================================
# 分析
# ================================================================
print()
print("=" * 85)
print("分析")
print("=" * 85)
for face_label, frange in [('U', range(0,9)), ('R', range(9,18))]:
    n_cam = R_mat @ FACE_NORMALS[face_label]
    nz = float(n_cam[2])
    areas = []
    mpx = []
    for i in frange:
        poly = project_facelet_polygon(positions[i], uv_axes[i, 0], uv_axes[i, 1], rvec, tvec, K)
        if poly is not None:
            areas.append(cv2.contourArea(np.float32(poly)))
            h, w = img_bgr.shape[:2]
            pm = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(pm, [np.int32(poly)], 255)
            if obs.cube_mask is not None:
                mpx.append(cv2.countNonZero(cv2.bitwise_and(pm, obs.cube_mask)))
    avg_area = np.mean(areas) if areas else 0
    avg_px = np.mean(mpx) if mpx else 0
    status = "采样" if nz < -VISIBILITY_NZ_THRESHOLD else ("cull (|nz| < 0.48)" if nz < 0 else "HIDDEN (背面)")
    print(f"  {face_label}面: nz={nz:+.4f}  平均投影面积={avg_area:.0f}px²  平均cube_mask像素={avg_px:.0f}px  → {status}")

# 模型3D面元面积 (face-on) 与投影面积的比值
print()
u_nz = abs(float((R_mat @ FACE_NORMALS['U'])[2]))
r_nz = abs(float((R_mat @ FACE_NORMALS['R'])[2]))
print(f"  U面 |nz|={u_nz:.4f}  cos(off-normal)={u_nz:.4f}  投影缩放={u_nz*100:.1f}%")
print(f"  R面 |nz|={r_nz:.4f}  cos(off-normal)={r_nz:.4f}  投影缩放={r_nz*100:.1f}%")
print(f"  阈值要求 |nz| > {VISIBILITY_NZ_THRESHOLD}")

cap.release()
