"""生成锁机制 before/after 对比图"""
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
    COLOR_NAMES, get_lab_image, sample_facelet_masked,
    global_color_assignment, FACELET_TO_FACE, FACE_NORMALS,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon, _load_mahal_params,
)
from core.shared import camera_matrix

KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
VIDEO_PATH = PROJECT_ROOT / "test/label_color.MOV"
COLOR_STATS = PROJECT_ROOT / "test/module_d_state/development/color_analysis/mahal_params.json"

COLOR_ID_TO_BGR = {
    0: (255, 255, 255), 1: (50, 240, 240), 2: (60, 200, 60),
    3: (200, 90, 60), 4: (80, 80, 255), 5: (50, 165, 240), 7: (100, 100, 100),
}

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

assigned_no_lock, _, _, _ = global_color_assignment(flab, final_vis, confs, mahal_stats=None)
assigned_with_lock, _, _, _ = global_color_assignment(flab, final_vis, confs, mahal_stats=mahal_stats)


def draw_facelet_overlay(img, colors, theta1_d, theta2_d, rvec, tvec, K):
    vis = img.copy()
    pos = facelet_positions_with_morphology('z', theta1_d, theta2_d)
    uv = facelet_uv_axes_with_morphology('z', theta1_d, theta2_d)
    R_m, _ = cv2.Rodrigues(rvec)
    for i in range(54):
        face = FACELET_TO_FACE[i]
        n_cam = R_m @ FACE_NORMALS[face]
        if n_cam[2] >= -1e-3:
            continue
        poly = project_facelet_polygon(pos[i], uv[i, 0], uv[i, 1], rvec, tvec, K)
        cx = int(np.mean(poly[:, 0]))
        cy = int(np.mean(poly[:, 1]))
        bgr = COLOR_ID_TO_BGR.get(colors[i], (100, 100, 100))
        cv2.polylines(vis, [np.int32(poly)], True, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 11, bgr, -1)
        cv2.circle(vis, (cx, cy), 13, (0, 0, 0), 2)
        label = str(i)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.putText(vis, label, (cx - tw//2, cy - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, label, (cx - tw//2, cy - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def draw_color_grid(colors):
    h_cell, w_cell = 40, 40
    face_names = ['U', 'R', 'F', 'D', 'L', 'B']
    face_ranges = [range(0,9), range(9,18), range(18,27), range(27,36), range(36,45), range(45,54)]
    grid = np.zeros((h_cell * 3, w_cell * 3 * 6, 3), dtype=np.uint8)
    for fi, (fname, frange) in enumerate(zip(face_names, face_ranges)):
        x0 = fi * w_cell * 3
        for j, i in enumerate(frange):
            row, col = j // 3, j % 3
            y0 = row * h_cell
            xc = x0 + col * w_cell
            bgr = COLOR_ID_TO_BGR.get(colors[i], (60, 60, 60))
            cv2.rectangle(grid, (xc, y0), (xc + w_cell - 1, y0 + h_cell - 1),
                          tuple(int(c) for c in bgr), -1)
            cv2.rectangle(grid, (xc, y0), (xc + w_cell, y0 + h_cell), (50, 50, 50), 1)
            txt = str(i)
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
            cv2.putText(grid, txt, (xc + w_cell//2 - tw//2, y0 + h_cell//2 + th//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(grid, txt, (xc + w_cell//2 - tw//2, y0 + h_cell//2 + th//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(grid, fname, (x0 + 5, h_cell * 3 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(grid, fname, (x0 + 5, h_cell * 3 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return grid


def label_img(img, text):
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    return img

p1 = label_img(draw_facelet_overlay(img_bgr, assigned_no_lock, theta1, theta2, rvec, tvec, K),
               f"A / No Lock (theta={theta1:.1f},{theta2:.1f})")
p2 = label_img(draw_facelet_overlay(img_bgr, assigned_with_lock, theta1, theta2, rvec, tvec, K),
               "B / With Mahalanobis Lock")
p3 = label_img(draw_color_grid(assigned_no_lock), "C / Grid (No Lock)")
p4 = label_img(draw_color_grid(assigned_with_lock), "D / Grid (With Lock)")

Hp = max(p1.shape[0], p2.shape[0])
Wp = max(p1.shape[1], p2.shape[1])
top = np.zeros((Hp, 2 * Wp, 3), dtype=np.uint8)
top[:p1.shape[0], :Wp] = p1
top[:p2.shape[0], Wp:] = p2
cv2.line(top, (Wp, 0), (Wp, Hp), (255, 255, 255), 2)

Hg = max(p3.shape[0], p4.shape[0])
Wg = max(p3.shape[1], p4.shape[1])
bottom = np.zeros((Hg, 2 * Wg, 3), dtype=np.uint8)
bottom[:p3.shape[0], :Wg] = p3
bottom[:p4.shape[0], Wg:] = p4
cv2.line(bottom, (Wg, 0), (Wg, Hg), (255, 255, 255), 2)

W_max = max(top.shape[1], bottom.shape[1])
if top.shape[1] < W_max:
    top_pad = np.zeros((top.shape[0], W_max, 3), dtype=np.uint8)
    top_pad[:, :top.shape[1]] = top
    top = top_pad
if bottom.shape[1] < W_max:
    bot_pad = np.zeros((bottom.shape[0], W_max, 3), dtype=np.uint8)
    bot_pad[:, :bottom.shape[1]] = bottom
    bottom = bot_pad

full = np.vstack([top, bottom])
cv2.line(full, (0, Hp), (W_max, Hp), (255, 255, 255), 2)

out_path = PROJECT_ROOT / "test/diag_lock_compare.jpg"
cv2.imwrite(str(out_path), full, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
print(f"已保存: {out_path}")

# 差异列表
print()
print("=== 分配差异 ===")
visible_indices = np.where(final_vis)[0]
changed = []
for fidx in visible_indices:
    c_no = assigned_no_lock[fidx]
    c_with = assigned_with_lock[fidx]
    if c_no != c_with:
        changed.append((fidx, c_no, c_with))
        print(f"  [{fidx:2d}] {COLOR_NAMES.get(c_no, '?'):6s} → {COLOR_NAMES.get(c_with, '?'):6s}")

if not changed:
    print("  (无差异)")

cap.release()
