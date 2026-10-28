"""验证 Mahalanobis 锁机制"""
import sys
from pathlib import Path
import cv2, numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_solver import PnPGeometrySolver
from core.module_d_state.bitboard_synthesizer import (
    COLOR_NAMES, LAB_WEIGHTS,
    get_lab_image, sample_facelet_masked, cluster_facelet_colors,
    global_color_assignment, FACELET_TO_FACE, FACE_NORMALS,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon, _load_mahal_params, _mahal_distance,
)
from core.shared import camera_matrix

KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
VIDEO_PATH = PROJECT_ROOT / "test/label_color.MOV"
COLOR_STATS = PROJECT_ROOT / "test/module_d_state/development/color_analysis/mahal_params.json"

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
print(f"theta=({theta1:.2f}, {theta2:.2f})")

positions = facelet_positions_with_morphology('z', theta1, theta2)
uv_axes = facelet_uv_axes_with_morphology('z', theta1, theta2)
R_mat, _ = cv2.Rodrigues(rvec)
img_lab = get_lab_image(img_bgr)

mahal_stats = _load_mahal_params(str(COLOR_STATS)) if COLOR_STATS.exists() else None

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
    color_lab, conf, spx, _raw = sample_facelet_masked(img_bgr, img_lab, poly, cube_mask, mahal_stats=mahal_stats)
    flab[i] = color_lab
    confs[i] = conf
    vmask[i] = True

final_vis = vis_mask & vmask
visible_indices = np.where(final_vis)[0]
print(f"visible facelets ({len(visible_indices)}): {visible_indices.tolist()}")

# Check Mahalanobis distances for key facelets
if mahal_stats is not None:
    print()
    print("=== Mahalanobis 距离 (r90 锁定检查) ===")
    for fidx in visible_indices:
        lab = flab[fidx]
        in_r90 = []
        for cid, st in mahal_stats.items():
            d = _mahal_distance(lab, st["center"], st["inv_cov"])
            if d <= st["radius_90"]:
                in_r90.append((cid, d))
        if len(in_r90) > 0:
            info = f"  命中: {[(COLOR_NAMES[c], f'{d:.1f}') for c,d in in_r90]}"
        else:
            info = "  无命中"
        print(f"  [{fidx:2d}] face={FACELET_TO_FACE[fidx]} Lab=({lab[0]:.1f},{lab[1]:.1f},{lab[2]:.1f}){info}")

# Run with and without mahal_stats
print()
print("=" * 60)
print("=== 对比: 有/无 Mahalanobis 锁 ===")
print("=" * 60)
assigned_no_lock, lc1, c2id1, s1 = global_color_assignment(flab, final_vis, confs, mahal_stats=None)
assigned_with_lock, lc2, c2id2, s2 = global_color_assignment(flab, final_vis, confs, mahal_stats=mahal_stats)

changed = []
for fidx in visible_indices:
    c_no = assigned_no_lock[fidx]
    c_with = assigned_with_lock[fidx]
    if c_no != c_with:
        changed.append((fidx, c_no, c_with))
        print(f"  [{fidx:2d}] {COLOR_NAMES.get(c_no, '?'):6s} → {COLOR_NAMES.get(c_with, '?'):6s}  (锁!)")

if not changed:
    print("  (所有 facelet 分配未变化)")

print()
print("=== 有锁时各色数量 ===")
counts = {cid: 0 for cid in range(6)}
for fidx in visible_indices:
    if assigned_with_lock[fidx] in counts:
        counts[assigned_with_lock[fidx]] += 1
for cid, cnt in counts.items():
    print(f"  {COLOR_NAMES[cid]:6s}: {cnt}/9")

# Print both grids side by side
print()
print("=== 颜色网格对比 ===")
face_names = ['U', 'R', 'F', 'D', 'L', 'B']
face_ranges = [range(0,9), range(9,18), range(18,27), range(27,36), range(36,45), range(45,54)]
print(f"{'Face':4s}  {'无锁':27s}  {'有锁':27s}")
print("-" * 62)
for fname, frange in zip(face_names, face_ranges):
    r1 = ' '.join(COLOR_NAMES.get(assigned_no_lock[i], '?')[:1] for i in frange)
    r2 = ' '.join(COLOR_NAMES.get(assigned_with_lock[i], '?')[:1] for i in frange)
    marker = " ***" if r1 != r2 else ""
    print(f"  {fname}: {r1} | {r2}{marker}")

cap.release()
