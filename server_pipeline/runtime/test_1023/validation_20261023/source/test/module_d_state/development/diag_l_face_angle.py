"""L 面投影角度诊断 + 可视化"""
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
    project_facelet_polygon, _load_mahal_params, UNKNOWN,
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
print(f"theta=({theta1:.2f}, {theta2:.2f})")

R_mat, _ = cv2.Rodrigues(rvec)
positions = facelet_positions_with_morphology('z', theta1, theta2)
uv_axes = facelet_uv_axes_with_morphology('z', theta1, theta2)
img_lab = get_lab_image(img_bgr)
mahal_stats = _load_mahal_params(str(COLOR_STATS)) if COLOR_STATS.exists() else None

# ---- 全 54 facelet 采样 ----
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
assigned, _, _, _ = global_color_assignment(flab, final_vis, confs, mahal_stats=mahal_stats)

# ================================================================
# Panel A: 相机空间法线 Z 分量 — 每面标注 n_cam_z 与掠射角
# ================================================================
face_letter_to_fi = {'U': 0, 'R': 1, 'F': 2, 'D': 3, 'L': 4, 'B': 5}
face_ranges = [range(0,9), range(9,18), range(18,27), range(27,36), range(36,45), range(45,54)]

panel_a = img_bgr.copy()
for fi_str, fn in FACE_NORMALS.items():
    n_cam = R_mat @ fn
    nz = n_cam[2]
    visible = nz < 0
    angle_from_normal = np.degrees(np.arccos(np.clip(abs(nz), 0, 1)))
    grazing_margin = 90.0 - angle_from_normal  # 离掠射还有多少度

    # 在面的中心位置标注
    fi = face_letter_to_fi[fi_str]
    # 取该面可见 facelet 的中点
    facelet_indices = list(face_ranges[fi])
    facelet_positions_2d = []
    for i in facelet_indices:
        if vis_mask[i]:
            poly = project_facelet_polygon(positions[i], uv_axes[i,0], uv_axes[i,1], rvec, tvec, K)
            if poly is not None:
                cx = int(np.mean(poly[:, 0]))
                cy = int(np.mean(poly[:, 1]))
                facelet_positions_2d.append((cx, cy))

    if facelet_positions_2d:
        avg_x = int(np.mean([p[0] for p in facelet_positions_2d]))
        avg_y = int(np.mean([p[1] for p in facelet_positions_2d]))
        color = (0, 255, 0) if visible else (0, 0, 255)
        status = "VIS" if visible else "HID"
        txt1 = f"{fi_str}: nz={nz:+.3f}"
        txt2 = f"{status} off-normal={angle_from_normal:.0f}deg margin={grazing_margin:.0f}deg"
        cv2.putText(panel_a, txt1, (avg_x - 60, avg_y - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2, cv2.LINE_AA)
        cv2.putText(panel_a, txt2, (avg_x - 80, avg_y + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 2, cv2.LINE_AA)

cv2.putText(panel_a, "A / Face normals in camera space (n_cam_z < 0 = visible)",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 3)
cv2.putText(panel_a, "A / Face normals in camera space (n_cam_z < 0 = visible)",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

# ================================================================
# Panel B: L 面 facelet 放大视图 — 投影多边形 + nz 值 + 采样像素数
# ================================================================
panel_b = img_bgr.copy()
# 只画 L 面 (36-44)
for i in range(36, 45):
    if not vis_mask[i]:
        continue
    poly = project_facelet_polygon(positions[i], uv_axes[i,0], uv_axes[i,1], rvec, tvec, K)
    if poly is None:
        continue
    cx = int(np.mean(poly[:, 0]))
    cy = int(np.mean(poly[:, 1]))

    n_cam = R_mat @ FACE_NORMALS[FACELET_TO_FACE[i]]
    nz = n_cam[2]
    angle = np.degrees(np.arccos(np.clip(-nz, 0, 1)))

    # 多边形面积
    poly_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_mask, [np.int32(poly)], 255)
    proj_area = cv2.countNonZero(poly_mask)
    if cube_mask is not None:
        inter = cv2.bitwise_and(poly_mask, cube_mask)
        sample_px = cv2.countNonZero(inter)
    else:
        sample_px = 0

    # 颜色编码: 白=高可靠性, 黄=中等, 红=低
    if abs(nz) > 0.6:
        rect_color = (0, 255, 0)  # 绿色边框 = 接近正对
    elif abs(nz) > 0.35:
        rect_color = (0, 220, 255)  # 黄色边框 = 中等倾斜
    else:
        rect_color = (0, 0, 255)  # 红色边框 = 严重掠射

    cv2.polylines(panel_b, [np.int32(poly)], True, rect_color, 2, cv2.LINE_AA)

    # 填充分配的颜色
    bgr = COLOR_ID_TO_BGR.get(assigned[i], (100, 100, 100))
    cv2.circle(panel_b, (cx, cy), 10, bgr, -1)
    cv2.circle(panel_b, (cx, cy), 11, (0, 0, 0), 1)

    # 标注: ID, nz, 像素数, Lab
    lab = flab[i]
    txt1 = f"#{i} nz={nz:.2f}"
    txt2 = f"{sample_px}px L={lab[0]:.0f}"
    (tw, th), _ = cv2.getTextSize(txt1, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
    cv2.putText(panel_b, txt1, (cx - tw//2, cy - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(panel_b, txt1, (cx - tw//2, cy - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(panel_b, txt2, (cx - tw//2, cy + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(panel_b, txt2, (cx - tw//2, cy + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1, cv2.LINE_AA)

cv2.putText(panel_b, "B / L-face facelets (36-44): projected polygon + n_cam_z + sample pixels",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 3)
cv2.putText(panel_b, "B / L-face facelets (36-44): projected polygon + n_cam_z + sample pixels",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

# ================================================================
# Panel C: 6 面法线俯视图 — 相机在 +z 方向
# ================================================================
panel_c = np.zeros((400, 700, 3), dtype=np.uint8)
panel_c[:] = (30, 30, 30)
cx_c, cy_c = 350, 200

# 在 camera 坐标系中显示各面法线
for fi_str, fn in FACE_NORMALS.items():
    n_cam = R_mat @ fn
    # 画法线箭头 (取 xy 分量投影到 2D 俯视图)
    dx = float(n_cam[0]) * 100
    dy = float(-n_cam[1]) * 100  # 翻转 y 轴
    end_x = int(cx_c + dx)
    end_y = int(cy_c + dy)

    nz = n_cam[2]
    visible = nz < 0
    color = (0, 255, 0) if visible else (100, 100, 100)
    thickness = 3 if visible else 1

    cv2.arrowedLine(panel_c, (cx_c, cy_c), (end_x, end_y), color, thickness, cv2.LINE_AA, tipLength=0.15)

    # 标注
    txt = f"{fi_str} (nz={nz:+.2f})"
    cv2.putText(panel_c, txt, (end_x + 5, end_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

# 相机视线
cv2.arrowedLine(panel_c, (cx_c, cy_c), (cx_c, cy_c - 120), (255, 255, 0), 2, cv2.LINE_AA, tipLength=0.12)
cv2.putText(panel_c, "CAM +z", (cx_c - 25, cy_c - 130),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)

# 俯视角度的量化表
y0 = 60
cv2.putText(panel_c, "C / Top-down view of face normals in camera space", (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

# 右侧表格
table_x = 20
table_y = 310
cv2.putText(panel_c, f"{'Face':6s} {'n_cam_z':>8s} {'off-normal':>10s} {'grazing_margin':>14s} {'verdict':>10s}",
            (table_x, table_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
for j, fi_str in enumerate(['U', 'R', 'F', 'D', 'L', 'B']):
    fn = FACE_NORMALS[fi_str]
    n_cam = R_mat @ fn
    nz = n_cam[2]
    angle = np.degrees(np.arccos(np.clip(abs(nz), 0, 1)))
    margin = 90.0 - angle
    visible = nz < 0

    if angle > 80:
        verdict = "CRITICAL"
        vcolor = (0, 0, 255)
    elif angle > 65:
        verdict = "LOW"
        vcolor = (0, 220, 255)
    elif angle > 45:
        verdict = "OK"
        vcolor = (0, 255, 0)
    else:
        verdict = "GOOD"
        vcolor = (0, 255, 0)

    if not visible:
        verdict = "HIDDEN"
        vcolor = (100, 100, 100)

    row = f"{fi_str:6s} {nz:+8.3f} {angle:9.1f}deg {margin:13.1f}deg"
    cv2.putText(panel_c, row, (table_x + 10, table_y + 25 + j * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)
    cv2.putText(panel_c, verdict, (table_x + 400, table_y + 25 + j * 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, vcolor, 1)

# ================================================================
# Panel D: 每个可见 facelet 的详细数据表
# ================================================================
panel_d = np.zeros((600, 900, 3), dtype=np.uint8)
panel_d[:] = (25, 25, 25)

y = 30
cv2.putText(panel_d, "D / All visible facelets: n_cam_z vs sampled Lab", (10, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
y += 28

header = f"{'ID':>4s} {'F':>3s} {'n_cam_z':>8s} {'off-norm':>9s} {'px':>6s} {'L':>7s} {'a':>7s} {'b':>7s} {'conf':>6s} {'assign':>8s}"
cv2.putText(panel_d, header, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
y += 20

visible_indices = np.where(final_vis)[0]
# 按 n_cam_z 绝对值排序 — 越接近 0 越靠前 (越掠射)
face_nz = {}
for i in visible_indices:
    n_cam = R_mat @ FACE_NORMALS[FACELET_TO_FACE[i]]
    face_nz[i] = float(n_cam[2])

sorted_by_nz = sorted(visible_indices, key=lambda i: abs(face_nz[i]))

for i in sorted_by_nz:
    nz = face_nz[i]
    angle = np.degrees(np.arccos(np.clip(abs(nz), 0, 1)))

    # 颜色编码
    if abs(nz) < 0.25:
        row_color = (80, 80, 255)  # 红色 = 危险掠射
    elif abs(nz) < 0.4:
        row_color = (80, 200, 255)  # 黄色
    else:
        row_color = (180, 180, 180)  # 灰色 = OK

    face = FACELET_TO_FACE[i]
    lab = flab[i]
    cname = COLOR_NAMES.get(assigned[i], '?')

    # 计算多边形面积和采样像素
    if polys[i] is not None:
        pm = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(pm, [np.int32(polys[i])], 255)
        pa = cv2.countNonZero(pm)
        if cube_mask is not None:
            inter = cv2.bitwise_and(pm, cube_mask)
            spx = cv2.countNonZero(inter)
        else:
            spx = 0
    else:
        pa, spx = 0, 0

    row = f"{i:4d} {face:>3s} {nz:+8.3f} {angle:8.1f}deg {spx:5d}  {lab[0]:6.1f} {lab[1]:6.1f} {lab[2]:6.1f} {confs[i]:6.3f} {cname:>8s}"
    cv2.putText(panel_d, row, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, row_color, 1)
    y += 16

# 图例
legend_y = y + 10
cv2.putText(panel_d, "Legend: RED=|nz|<0.25(extreme grazing)  YELLOW=|nz|<0.4  GRAY=OK",
            (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)

# ================================================================
# 拼接四面板
# ================================================================
def pad_to_match(imgs, axis=0):
    """沿 axis 拼接前, 补齐尺寸"""
    if axis == 0:  # 水平拼接 (height 一致)
        max_h = max(im.shape[0] for im in imgs)
        padded = []
        for im in imgs:
            if im.shape[0] < max_h:
                p = np.zeros((max_h, im.shape[1], 3), dtype=np.uint8)
                p[:im.shape[0], :] = im
                padded.append(p)
            else:
                padded.append(im)
        return padded
    else:  # 垂直拼接 (width 一致)
        max_w = max(im.shape[1] for im in imgs)
        padded = []
        for im in imgs:
            if im.shape[1] < max_w:
                p = np.zeros((im.shape[0], max_w, 3), dtype=np.uint8)
                p[:, :im.shape[1]] = im
                padded.append(p)
            else:
                padded.append(im)
        return padded

top_row = pad_to_match([panel_a, panel_b], axis=0)
top = np.hstack(top_row)
cv2.line(top, (panel_a.shape[1], 0), (panel_a.shape[1], top.shape[0]), (255, 255, 255), 2)

bot_row = pad_to_match([panel_c, panel_d], axis=0)
bottom = np.hstack(bot_row)
cv2.line(bottom, (panel_c.shape[1], 0), (panel_c.shape[1], bottom.shape[0]), (255, 255, 255), 2)

full = pad_to_match([top, bottom], axis=1)
full = np.vstack(full)
cv2.line(full, (0, top.shape[0]), (full.shape[1], top.shape[0]), (255, 255, 255), 2)

out_path = PROJECT_ROOT / "test/diag_l_face_angle.jpg"
cv2.imwrite(str(out_path), full, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
print(f"\n已保存: {out_path}")

# 文本总结
print()
print("=" * 70)
print("L 面投影角度分析")
print("=" * 70)
for i in range(36, 45):
    if not final_vis[i]:
        print(f"  [{i}] 不可见")
        continue
    n_cam = R_mat @ FACE_NORMALS[FACELET_TO_FACE[i]]
    nz = n_cam[2]
    angle = np.degrees(np.arccos(np.clip(-nz, 0, 1)))
    lab = flab[i]
    print(f"  [{i}] nz={nz:+.3f}  偏离正对={angle:.1f}deg  Lab=({lab[0]:.0f},{lab[1]:.0f},{lab[2]:.0f})  conf={confs[i]:.3f}  -> {COLOR_NAMES.get(assigned[i],'?')}")

cap.release()
