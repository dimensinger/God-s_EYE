"""诊断 frame 1500：所有面元投影面积，找出能选中 0-14+16,17 而排除 15+18-53 的阈值"""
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
    FACELET_TO_FACE, FACE_NORMALS,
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
raw_seg = obs.cube_mask.copy()
obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)

gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
edges = cv2.Canny(masked_gray, 40, 140)
inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
edges[inner == 0] = 0
xb, yb, wb, hb = obs.cube_bbox
bbox_area = wb * hb
min_len = max(20, int(min(wb, hb) * 1.0 / 8))
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=25, minLineLength=min_len, maxLineGap=12)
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

print(f"frame 1500  theta=({theta1:.2f}, {theta2:.2f})")
print(f"bbox = ({xb},{yb},{wb},{hb})  bbox_area = {bbox_area}")
print(f"bbox 对角线长度 = {np.sqrt(wb**2 + hb**2):.0f} px")
print()

# 计算所有面元的投影面积（与 cube_mask 的交集）
rows = []
for i in range(54):
    face = FACELET_TO_FACE[i]
    poly = project_facelet_polygon(positions[i], uv_axes[i, 0], uv_axes[i, 1], rvec, tvec, K)
    if poly is None:
        rows.append((i, face, 0, 0, 0.0))
        continue
    h_img, w_img = img_bgr.shape[:2]
    pm = np.zeros((h_img, w_img), dtype=np.uint8)
    cv2.fillPoly(pm, [np.int32(poly)], 255)
    poly_area = cv2.countNonZero(pm)
    if obs.cube_mask is not None:
        inter = cv2.bitwise_and(pm, obs.cube_mask)
        mask_px = cv2.countNonZero(inter)
    else:
        mask_px = poly_area
    frac = mask_px / bbox_area if bbox_area > 0 else 0.0
    rows.append((i, face, poly_area, mask_px, frac))

rows.sort(key=lambda x: x[3], reverse=True)

print(f"{'ID':>4s} {'face':>5s} {'poly':>8s} {'mask∩':>8s} {'f=∩/bbox':>10s} {'选中?':>6s}")
print("-" * 55)

# 目标: 选中 0-14 和 16,17   排除 15, 18-53
target_in = set(range(0, 15)) | {16, 17}   # 0-14, 16, 17
target_out = {15} | set(range(18, 54))       # 15, 18-53

# 找出能让所有 target_in 通过、且所有 target_out 被排除的 f 范围
in_fracs = []
out_fracs = []
for i, face, poly_area, mask_px, frac in rows:
    if mask_px == 0:
        continue
    if i in target_in:
        in_fracs.append(frac)
    elif i in target_out:
        out_fracs.append(frac)

in_fracs.sort()
out_fracs.sort()

print(f"\n目标面元 (0-14, 16,17) 的 f 值范围: [{in_fracs[0]:.6f}, {in_fracs[-1]:.6f}]")
print(f"排除面元 (15, 18-53) 的 f 值范围: [{out_fracs[0]:.6f}, {out_fracs[-1]:.6f}]")

# 可行的 f 区间
if in_fracs and out_fracs:
    min_in = min(in_fracs)  # 目标面元中最小的 f
    max_out = max(out_fracs)  # 排除面元中最大的 f
    print(f"\n可行 f 范围: ({max_out:.6f}, {min_in:.6f})")
    print(f"  f 必须 > {max_out:.6f} 才能排除所有非目标面元")
    print(f"  f 必须 <= {min_in:.6f} 才能包含所有目标面元")
    if max_out < min_in:
        f_mid = (max_out + min_in) / 2
        print(f"  推荐 f = {f_mid:.6f}")
        print(f"  或 bbox对角线比例: {f_mid * bbox_area:.0f} px²")
    else:
        print(f"  ⚠ 无可行区间！max_out >= min_in")
        print(f"  最接近的边界: 目标面元最小 @ ID with f={min_in:.6f}")
        print(f"                排除面元最大 @ ID with f={max_out:.6f}")

# 详细列表，按 f 排序
print(f"\n{'ID':>4s} {'face':>5s} {'mask∩':>8s} {'f':>10s} {'目标?':>6s}")
print("-" * 45)
for i, face, poly_area, mask_px, frac in sorted(rows, key=lambda x: x[4], reverse=True):
    if mask_px == 0:
        continue
    in_target = "IN" if i in target_in else ("OUT" if i in target_out else " - ")
    print(f"{i:4d} {face:>5s} {mask_px:8d} {frac:10.6f} {in_target:>6s}")

cap.release()
