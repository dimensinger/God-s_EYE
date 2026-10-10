"""追踪 global_color_assignment 内部决策"""
import sys, json
from pathlib import Path
import cv2, numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_solver import PnPGeometrySolver
from core.module_d_state.bitboard_synthesizer import (
    COLOR_NAMES, LAB_WEIGHTS, FACE_BIAS, UNKNOWN,
    get_lab_image, sample_facelet_masked, cluster_facelet_colors,
    FACELET_TO_FACE, FACE_NORMALS,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon,
    infer_layout_from_centers,
)
from core.shared import camera_matrix

KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
VIDEO_PATH = PROJECT_ROOT / "test/label_color.MOV"

cap = cv2.VideoCapture(str(VIDEO_PATH))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25, device="mps")
geometry = PnPGeometrySolver(K, canny_low=40, canny_high=140, hough_thresh=25,
    hough_max_gap=12, min_line_frac=1.0/8, n_candidates=200, top_k=12,
    max_nfev=100, w_center=0.5, w_corner=1.0, w_bbox=0.5)

frame_idx = 2400
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
ret, img_bgr = cap.read()
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
obs = FrameObservation(frame_id=frame_idx, image_bgr=img_bgr, image_gray=img_gray)

detector.process(obs)
segmenter.process(obs)
geometry.process(obs)

rvec, tvec = obs.rvec, obs.tvec
theta1, theta2 = obs.theta1_deg, obs.theta2_deg
cube_mask = obs.cube_mask

positions = facelet_positions_with_morphology('z', theta1, theta2)
uv_axes = facelet_uv_axes_with_morphology('z', theta1, theta2)
R_mat, _ = cv2.Rodrigues(rvec)
img_lab = get_lab_image(img_bgr)

vis_mask = np.zeros(54, dtype=bool)
for i in range(54):
    n_cam = R_mat @ FACE_NORMALS[FACELET_TO_FACE[i]]
    if n_cam[2] < 0:
        vis_mask[i] = True

polys = [None] * 54
for i in range(54):
    if vis_mask[i]:
        polys[i] = project_facelet_polygon(positions[i], uv_axes[i,0], uv_axes[i,1], rvec, tvec, K)

h, w = img_bgr.shape[:2]
flab = np.zeros((54, 3), dtype=np.float32)
confs = np.zeros(54, dtype=np.float32)
vmask = np.zeros(54, dtype=bool)

for i in range(54):
    if not vis_mask[i] or polys[i] is None:
        continue
    poly = polys[i]
    if cube_mask is not None:
        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [np.int32(poly)], 255)
        poly_area = cv2.countNonZero(poly_mask)
        if poly_area == 0:
            continue
        inter = cv2.bitwise_and(poly_mask, cube_mask)
        if cv2.countNonZero(inter) < 0.15 * poly_area:
            continue
        cx_p = int(np.mean(poly[:, 0]))
        cy_p = int(np.mean(poly[:, 1]))
        if not (0 <= cx_p < w and 0 <= cy_p < h and cube_mask[cy_p, cx_p] > 0):
            continue
    color_lab, conf, spx, _raw = sample_facelet_masked(img_bgr, img_lab, poly, cube_mask)
    flab[i] = color_lab
    confs[i] = conf
    vmask[i] = True

final_vis = vis_mask & vmask
visible_indices = np.where(final_vis)[0]
n_vis = len(visible_indices)

# ================================================================
# Step by step through global_color_assignment
# ================================================================
n_per_color = 9
assigned = [UNKNOWN] * 54

learned_centers, cluster_to_color_id = cluster_facelet_colors(flab, final_vis)

print("=== 聚类中心 → 颜色映射 ===")
for ci in range(6):
    cid = cluster_to_color_id[ci]
    print(f"  cluster {ci} -> {COLOR_NAMES[cid]} ({cid})  center=({learned_centers[ci][0]:.1f},{learned_centers[ci][1]:.1f},{learned_centers[ci][2]:.1f})")

# Step 3: layout inference
from core.module_d_state.bitboard_synthesizer import _CENTER_IDX_TO_FACE
inferred_layout, sigma = infer_layout_from_centers(flab, final_vis, learned_centers, cluster_to_color_id)
print(f"\ninferred_layout = {inferred_layout}")
print(f"sigma =\n{sigma}")

# Step 4: face_expected_color
face_expected_color = {}
if inferred_layout is not None:
    face_expected_color = inferred_layout.copy()
    print("\n使用推断布局:")
else:
    for idx, face in _CENTER_IDX_TO_FACE.items():
        if not final_vis[idx]:
            continue
        diff = (flab[idx] - learned_centers) * LAB_WEIGHTS
        cluster = int(np.argmin(np.sum(diff ** 2, axis=1)))
        face_expected_color[face] = int(cluster_to_color_id[cluster])
    print("\n回退到中心颜色:")

for face, cid in face_expected_color.items():
    face_letter = ['U','R','F','D','L','B'][face]
    print(f"  face {face_letter} ({face}): expected {COLOR_NAMES[cid]} ({cid})")

# Step 5: build cost_matrix (WITH face_bias)
from scipy.optimize import linear_sum_assignment
cost_matrix = np.zeros((n_vis, 6), dtype=np.float64)
for i, fidx in enumerate(visible_indices):
    conf = max(float(confs[fidx]), 0.0)
    penalty = 1.0 / (conf + 1e-5)
    diff = (flab[fidx] - learned_centers) * LAB_WEIGHTS
    costs = np.sum(diff ** 2, axis=1) * penalty

    face = FACELET_TO_FACE[fidx]
    biased_cluster = -1
    if face in face_expected_color:
        expected_cid = face_expected_color[face]
        for ci, cid in enumerate(cluster_to_color_id):
            if cid == expected_cid:
                costs[ci] *= FACE_BIAS
                biased_cluster = ci
                break

    cost_matrix[i] = costs

expanded = np.repeat(cost_matrix, n_per_color, axis=1)
row_ind, col_ind = linear_sum_assignment(expanded)

print(f"\n=== 匈牙利分配结果 ===")
for r, c in zip(row_ind, col_ind):
    fidx = visible_indices[r]
    cluster_id = c // n_per_color
    cid = int(cluster_to_color_id[cluster_id])
    assigned[fidx] = cid

    # 这个 facelet 的 cost 排名
    raw_costs = cost_matrix[r].copy()
    # 反推 face_bias 前 cost
    face = FACELET_TO_FACE[fidx]
    if face in face_expected_color:
        expected_cid = face_expected_color[face]
        for ci, cid2 in enumerate(cluster_to_color_id):
            if cid2 == expected_cid:
                raw_costs[ci] /= FACE_BIAS
                break

    sorted_clusters = np.argsort(cost_matrix[r])
    white_cost = cost_matrix[r, 0]  # cluster 0 = White
    is_white = cid == 0
    marker = ""
    if fidx in [41, 51, 52, 53, 46, 42, 40, 39]:
        marker = f" ← {'正确' if is_white else '???'}"

    print(f"  [{fidx:2d}] face={face} -> cluster {cluster_id} = {COLOR_NAMES[cid]:6s} ({cid}) "
          f"cost_to_W={white_cost:.1f} conf={confs[fidx]:.3f}{marker}")

# 找出 face_bias 的影响
print(f"\n=== Face_bias 对目标 facelet 的影响 ===")
for fidx in [41, 51, 52, 53, 40, 39, 46, 42]:
    row_i = list(visible_indices).index(fidx)
    face = FACELET_TO_FACE[fidx]
    print(f"\n  [{fidx:2d}] face={face} Lab=({flab[fidx][0]:.1f},{flab[fidx][1]:.1f},{flab[fidx][2]:.1f}) conf={confs[fidx]:.3f}")
    for ci in range(6):
        cid = cluster_to_color_id[ci]
        raw_cost = cost_matrix[row_i, ci]
        # Check if biased
        biased = False
        if face in face_expected_color and face_expected_color[face] == cid:
            biased = True
        print(f"    cluster {ci} -> {COLOR_NAMES[cid]:6s} ({cid}): cost={raw_cost:.1f}{' (biased x0.85)' if biased else ''}")

# 最终颜色网格
print(f"\n=== 最终颜色网格 ===")
face_names = ['U', 'R', 'F', 'D', 'L', 'B']
face_ranges = [range(0,9), range(9,18), range(18,27), range(27,36), range(36,45), range(45,54)]
for fname, frange in zip(face_names, face_ranges):
    row_str = []
    for i in frange:
        if final_vis[i]:
            row_str.append(COLOR_NAMES.get(assigned[i], '?')[:1])
        else:
            row_str.append('?')
    print(f"  {fname}: {' '.join(row_str[0:3])} | {' '.join(row_str[3:6])} | {' '.join(row_str[6:9])}")

cap.release()
