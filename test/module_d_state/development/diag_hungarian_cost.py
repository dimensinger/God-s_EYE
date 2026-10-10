"""诊断匈牙利实际 cost 排名"""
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
    COLOR_NAMES, STD_LAB_PALETTE, LAB_WEIGHTS,
    get_lab_image, sample_facelet_masked, cluster_facelet_colors,
    global_color_assignment, FACELET_TO_FACE, FACE_NORMALS,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon,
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
learned_centers, cluster_to_color_id = cluster_facelet_colors(flab, final_vis)

# ================================================================
# 匈牙利 cost = weighted Lab d² / conf
# ================================================================
visible_idx = np.where(final_vis)[0]
n_vis = len(visible_idx)

cost_6 = np.zeros((n_vis, 6), dtype=np.float64)
for row, fidx in enumerate(visible_idx):
    conf = max(float(confs[fidx]), 1e-5)
    penalty = 1.0 / conf
    diff = (flab[fidx] - learned_centers) * LAB_WEIGHTS
    costs = np.sum(diff ** 2, axis=1) * penalty
    cost_6[row] = costs

white_col = int(np.where(cluster_to_color_id == 0)[0][0])
blue_col = int(np.where(cluster_to_color_id == 3)[0][0])

# 按到 White 的 cost 排序
white_costs = [(cost_6[row, white_col], int(visible_idx[row]),
                confs[int(visible_idx[row])], flab[int(visible_idx[row])])
               for row in range(n_vis)]
white_costs.sort()

assigned, lc, c2id, sigma = global_color_assignment(flab, final_vis, confs)

print("=" * 90)
print("匈牙利 Cost 排名: cost = weighted_Lab_d² / confidence")
print("(这才是 Hungarian 算法实际用的排序依据)")
print("=" * 90)
print(f"\n学到的 White 中心: L={learned_centers[white_col][0]:.1f}, a={learned_centers[white_col][1]:.1f}, b={learned_centers[white_col][2]:.1f}")
print(f"学到的 Blue  中心: L={learned_centers[blue_col][0]:.1f}, a={learned_centers[blue_col][1]:.1f}, b={learned_centers[blue_col][2]:.1f}")
print(f"\n{'排名':>4s} {'ID':>3s} {'Lab':>24s} {'d²_to_W':>9s} {'conf':>7s} {'cost_to_W':>10s} {'cost_to_B':>10s} {'W/B比':>7s} {'结果':>7s}")
print("-" * 95)

for rank, (cost_w, fidx, conf, lab) in enumerate(white_costs):
    row_idx = list(visible_idx).index(fidx)
    cost_b = cost_6[row_idx, blue_col]
    ratio = cost_b / (cost_w + 1e-6)
    fate = COLOR_NAMES.get(assigned[fidx], '?')
    marker = ""
    if rank >= 9 and assigned[fidx] != 0:
        marker = "← 挤出"
    elif rank < 9 and assigned[fidx] != 0:
        marker = "← ?"
    print(f"{rank+1:4d} [{fidx:2d}] ({lab[0]:5.1f},{lab[1]:6.1f},{lab[2]:6.1f}) {cost_w:9.1f} {conf:7.3f} {cost_w:10.1f} {cost_b:10.1f} {ratio:7.1f}x {fate:7s} {marker}")

print(f"\n=== 分析 ===")
print(f"\n被挤出 White 但 cost_to_W 很低的高置信度 facelet:")
for rank, (cost_w, fidx, conf, lab) in enumerate(white_costs):
    if rank >= 9 and assigned[fidx] != 0 and conf > 0.5:
        row_idx = list(visible_idx).index(fidx)
        cost_b = cost_6[row_idx, blue_col]
        print(f"  [{fidx:2d}] cost_to_W={cost_w:.1f} conf={conf:.3f}  到 Blue={cost_b:.1f}  -> 分到 {COLOR_NAMES.get(assigned[fidx],'?')}")

print(f"\n低 conf (<0.2) 却拿到 White 的 facelet:")
for rank, (cost_w, fidx, conf, lab) in enumerate(white_costs):
    if assigned[fidx] == 0 and conf < 0.2:
        print(f"  [{fidx:2d}] cost_to_W={cost_w:.1f} conf={conf:.3f} Lab=({lab[0]:.1f},{lab[1]:.1f},{lab[2]:.1f})")

# 核心问题：匈牙利是不是做对了？
# 如果有 13 个 facelet 竞争 9 个 White 槽，排 1-9 拿到 White，排 10-13 被挤出
# 那被挤出的 facelet 是否真的比拿到 White 的"更不白"？
print(f"\n=== 面归属推断 ===")
# 检查 face bias 是否影响了结果
from core.module_d_state.bitboard_synthesizer import FACELET_TO_FACE as F2F
for fidx in [46, 42]:
    face = F2F[fidx]
    print(f"  [{fidx:2d}] face={face}")

cap.release()
