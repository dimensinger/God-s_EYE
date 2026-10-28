"""诊断 Frame 2400 特定 facelet 的颜色分类"""
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_solver import PnPGeometrySolver
from core.module_d_state.bitboard_synthesizer import (
    BitboardSynthesizer, COLOR_NAMES, STD_LAB_PALETTE, LAB_WEIGHTS,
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

if obs.rvec is None:
    print("Pose failed!")
    cap.release()
    sys.exit(1)

print(f"theta=({obs.theta1_deg:.2f}, {obs.theta2_deg:.2f})")

theta1, theta2 = obs.theta1_deg, obs.theta2_deg
rvec, tvec = obs.rvec, obs.tvec
cube_mask = obs.cube_mask
image_bgr = obs.image_bgr

positions = facelet_positions_with_morphology('z', theta1, theta2)
uv_axes = facelet_uv_axes_with_morphology('z', theta1, theta2)
R_mat, _ = cv2.Rodrigues(rvec)
img_lab = get_lab_image(image_bgr)

target_ids = [16, 45, 46, 47]

print("\n=== Stage 1: 原始 Lab 颜色 ===")
for i in target_ids:
    face = FACELET_TO_FACE[i]
    n_cam = R_mat @ FACE_NORMALS[face]
    visible = n_cam[2] < 0
    print(f"\nFacelet {i} (face={face}, visible={visible}):")
    if not visible:
        print("  backface culled")
        continue

    poly = project_facelet_polygon(positions[i], uv_axes[i, 0], uv_axes[i, 1], rvec, tvec, K)
    color_lab, conf, px, _raw = sample_facelet_masked(image_bgr, img_lab, poly, cube_mask)
    print(f"  Lab raw: L={color_lab[0]:.1f}, a={color_lab[1]:.1f}, b={color_lab[2]:.1f}")
    print(f"  confidence={conf:.3f}, n_pixels={len(px)}")

    print(f"  到 WCA 标准色加权距离:")
    for cid in range(6):
        std = STD_LAB_PALETTE[cid]
        diff = (color_lab - std) * LAB_WEIGHTS
        d = float(np.sqrt(np.sum(diff**2)))
        print(f"    {COLOR_NAMES[cid]:6s} ({cid}): d={d:.1f}")

# Full Module D sampling
print("\n=== 全部 54 facelet Stage 1 采样 ===")
vis_mask = np.zeros(54, dtype=bool)
for i in range(54):
    face = FACELET_TO_FACE[i]
    n_cam = R_mat @ FACE_NORMALS[face]
    if n_cam[2] < 0:
        vis_mask[i] = True

polys = [None] * 54
for i in range(54):
    if not vis_mask[i]:
        continue
    polys[i] = project_facelet_polygon(positions[i], uv_axes[i, 0], uv_axes[i, 1], rvec, tvec, K)

h, w = image_bgr.shape[:2]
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
        inter_area = cv2.countNonZero(inter)
        if inter_area < 0.15 * poly_area:
            continue
        cx_p = int(np.mean(poly[:, 0]))
        cy_p = int(np.mean(poly[:, 1]))
        if not (0 <= cx_p < w and 0 <= cy_p < h and cube_mask[cy_p, cx_p] > 0):
            continue
    color_lab, conf, spx, _raw = sample_facelet_masked(image_bgr, img_lab, poly, cube_mask)
    flab[i] = color_lab
    confs[i] = conf
    vmask[i] = True

final_vis = vis_mask & vmask
print(f"最终可见 facelet: {np.where(final_vis)[0].tolist()}")
print(f"可见数: {final_vis.sum()}")

# Stage 2 聚类
learned_centers, cluster_to_color_id = cluster_facelet_colors(flab, final_vis)

print(f"\n=== Stage 2: 学到的 6 个聚类中心 (Lab) ===")
for ci in range(6):
    cid = cluster_to_color_id[ci]
    print(f"  Cluster {ci} -> {COLOR_NAMES[cid]:6s} ({cid}): L={learned_centers[ci][0]:.1f}, a={learned_centers[ci][1]:.1f}, b={learned_centers[ci][2]:.1f}")

print(f"\n=== 目标 facelet 到各聚类中心的加权距离 ===")
for i in target_ids:
    if not final_vis[i]:
        print(f"\nFacelet {i} (face={FACELET_TO_FACE[i]}): FINAL MASK 不可见")
        continue
    print(f"\nFacelet {i} (face={FACELET_TO_FACE[i]}):")
    print(f"  Lab: L={flab[i][0]:.1f}, a={flab[i][1]:.1f}, b={flab[i][2]:.1f}, conf={confs[i]:.3f}")
    diffs = (flab[i] - learned_centers) * LAB_WEIGHTS
    dists = np.sqrt(np.sum(diffs**2, axis=1))
    sorted_idx = np.argsort(dists)
    for rank, ci in enumerate(sorted_idx):
        cid = cluster_to_color_id[ci]
        marker = " *** 最近" if rank == 0 else ""
        print(f"    {rank+1}. Cluster {ci} ({COLOR_NAMES[cid]:6s}): d={dists[ci]:.1f}{marker}")

print(f"\n=== WCA 标准调色板 (Lab) ===")
for cid in range(6):
    std = STD_LAB_PALETTE[cid]
    print(f"  {COLOR_NAMES[cid]:6s} ({cid}): L={std[0]:.1f}, a={std[1]:.1f}, b={std[2]:.1f}")

# 完整分配
assigned, lc, c2id, sigma = global_color_assignment(flab, final_vis, confs)
print(f"\n=== 最终分配结果 ===")
for i in target_ids:
    print(f"  Facelet {i}: {COLOR_NAMES.get(assigned[i], '?')} ({assigned[i]})")

# 附近的白色 facelet 作为对比
print(f"\n=== 被分配为 White 的 facelet 及其 Lab ===")
for i in range(54):
    if assigned[i] == 0:  # White
        info = ""
        if i in target_ids:
            info = " <=== TARGET"
        print(f"  Facelet {i} (face={FACELET_TO_FACE[i]}): L={flab[i][0]:.1f}, a={flab[i][1]:.1f}, b={flab[i][2]:.1f}, conf={confs[i]:.3f}{info}")

# 所有 facelet 的 Lab 概览
print(f"\n=== 全部可见 facelet Lab 一览 (按面分组) ===")
face_names = ['U', 'R', 'F', 'D', 'L', 'B']
face_ranges = [range(0,9), range(9,18), range(18,27), range(27,36), range(36,45), range(45,54)]
for fname, frange in zip(face_names, face_ranges):
    print(f"  {fname}:")
    for i in frange:
        if final_vis[i]:
            c = COLOR_NAMES.get(assigned[i], '?')
            marker = " ***" if i in target_ids else ""
            print(f"    [{i:2d}] L={flab[i][0]:5.1f} a={flab[i][1]:6.1f} b={flab[i][2]:6.1f} -> {c:6s} ({assigned[i]}){marker}")
        else:
            marker = " ***" if i in target_ids else ""
            print(f"    [{i:2d}] (不可见){marker}")

# ---- 可视化输出 ----
COLOR_ID_TO_BGR = {
    0: (255, 255, 255), 1: (50, 240, 240), 2: (60, 200, 60),
    3: (200, 90, 60), 4: (80, 80, 255), 5: (50, 165, 240), 7: (100, 100, 100),
}

def _draw_facelet_colors(img, rvec, tvec, theta1_d, theta2_d, colors, K, sample_px=None):
    vis = img.copy()
    H, W = vis.shape[:2]
    pos = facelet_positions_with_morphology('z', theta1_d, theta2_d)
    uv = facelet_uv_axes_with_morphology('z', theta1_d, theta2_d)
    R_mat, _ = cv2.Rodrigues(rvec)
    vis_faces_set = set()
    for face, n in FACE_NORMALS.items():
        if float((R_mat @ n)[2]) < 0.0:
            vis_faces_set.add(face)
    for i in range(54):
        face = FACELET_TO_FACE[i]
        if face not in vis_faces_set:
            continue
        n_cam = R_mat @ FACE_NORMALS[face]
        if n_cam[2] >= -1e-3:
            continue
        poly = project_facelet_polygon(pos[i], uv[i, 0], uv[i, 1], rvec, tvec, K)
        cx = int(np.mean(poly[:, 0]))
        cy = int(np.mean(poly[:, 1]))
        bgr = COLOR_ID_TO_BGR.get(colors[i], (100, 100, 100))
        cv2.polylines(vis, [np.int32(poly)], True, (255, 255, 255), 1, cv2.LINE_AA)
        if sample_px is not None and sample_px[i] is not None:
            px = sample_px[i]
            rows, cols = px[:, 0], px[:, 1]
            valid = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
            vis[rows[valid], cols[valid]] = bgr
        cv2.circle(vis, (cx, cy), 10, bgr, -1)
        cv2.circle(vis, (cx, cy), 12, (0, 0, 0), 2)
        label = str(i)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        cv2.putText(vis, label, (cx - tw//2, cy - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (cx - tw//2, cy - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1, cv2.LINE_AA)
    return vis

def _draw_mask_overlay(img, cube_mask):
    overlay = img.copy()
    if cube_mask is not None:
        overlay[cube_mask > 0] = (80, 80, 255)
    return cv2.addWeighted(overlay, 0.25, img, 0.75, 0)

sample_px_viz = [None] * 54
for i in range(54):
    if final_vis[i]:
        _, _, spx, _raw = sample_facelet_masked(image_bgr, img_lab, polys[i], cube_mask)
        sample_px_viz[i] = spx

p1 = _draw_mask_overlay(image_bgr, obs.cube_mask)
p2 = _draw_facelet_colors(image_bgr, rvec, tvec, theta1, theta2, assigned, K, sample_px=sample_px_viz)

def _label(img, text):
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return img

p1 = _label(p1, "A / cube mask")
p2 = _label(p2, "B / facelet colors (with ID)")

Hg = max(p1.shape[0], p2.shape[0])
Wg = max(p1.shape[1], p2.shape[1])
grid = np.zeros((Hg, 2 * Wg, 3), dtype=np.uint8)
grid[:p1.shape[0], :Wg] = p1
grid[:p2.shape[0], Wg:] = p2
cv2.line(grid, (Wg, 0), (Wg, Hg), (255, 255, 255), 2)

out_path = PROJECT_ROOT / "test/diag_facelet_2400.jpg"
cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
print(f"\n可视化已保存: {out_path}")

cap.release()
