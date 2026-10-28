# 历史诊断：旧检测器/旧姿态流程，仅用于复现实验。当前主管线统一使用run.py。
"""位姿解算诊断: 逐步骤日志 + 增强可视化.

对 finaltest.MOV 的指定帧运行 A→B→C 管线, 用 verbose 模式打印全量位姿日志,
生成包含中心点颜色标注、三轴 cost 对比、线框叠加的诊断图.

用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/rubiks-cube-perception
    python test/finaltest/diag_pose.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(_PROJECT_ROOT))

from scipy.optimize import linear_sum_assignment

from core.pipeline.observation import FrameObservation
from core.shared import refine_cube_mask, camera_matrix
from core.shared.cube_model import (
    CORNER_NAMES,
    FACE_NORMALS,
    FACELET_TO_FACE,
    get_dynamic_corners,
    model_edges_3d,
    visible_faces,
    facelet_positions_with_morphology,
    facelet_outward_normals_with_morphology,
)
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_pnp import line_angle_bucket
from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware, CORNER_ADJACENT_FACES
from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer
from core.temporal.beam_core.visualizer import draw_unfolded_net
from core.temporal.beam_core.beam_search import align_observed_to_standard

# ── 配置 ──────────────────────────────────────────────────────────────
VIDEO_PATH = "/Users/tcy/Documents/God_s_EyE/finaltest.MOV"
KP_MODEL = _PROJECT_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _PROJECT_ROOT / "models" / "segmentation" / "seg_best.pt"
MAHAL_PATH = str(_PROJECT_ROOT / "test" / "module_d_state" / "development" / "color_analysis" / "mahal_params.json")
OUT_DIR = _PROJECT_ROOT / "test" / "finaltest" / "diag_pose"
FRAMES_TO_TEST = [0, 5, 10, 15, 20, 25, 30]

FACE_NAMES = {0: 'U', 1: 'D', 2: 'F', 3: 'B', 4: 'L', 5: 'R'}
COLOR_NAMES = {0: "W", 1: "Y", 2: "G", 3: "B", 4: "R", 5: "O"}


# ── 可视化辅助 ────────────────────────────────────────────────────────

def draw_wireframe(img, sol, K, color=(0, 0, 0), thickness=1):
    """在图上叠加投影线框."""
    if sol['rvec'] is None:
        return
    axis = sol['axis'] or 'z'
    t1 = sol['theta1_deg'] or 0.0
    t2 = sol['theta2_deg'] or 0.0
    try:
        edges_3d, normals_3d = model_edges_3d(axis, t1, t2)
        R_mat, _ = cv2.Rodrigues(sol['rvec'])
        n_cam = normals_3d @ R_mat.T
        vis_mask = n_cam[:, 2] < -1e-3
        vis_idx = np.where(vis_mask)[0]
        if len(vis_idx) > 0:
            pts_3d = edges_3d[vis_idx].reshape(-1, 3)
            pts_2d, _ = cv2.projectPoints(pts_3d, sol['rvec'], sol['tvec'], K, None)
            for (p1, p2) in pts_2d.reshape(-1, 2, 2).astype(int):
                cv2.line(img, tuple(p1), tuple(p2), color, thickness, cv2.LINE_AA)
    except Exception:
        pass


def draw_facelet_ids(img, sol, K, offset_x=0, offset_y=0, font_scale=0.35):
    """在图上每个可见 facelet 中心绘制 ID 编号."""
    if sol['rvec'] is None:
        return
    axis = sol['axis'] or 'z'
    t1 = sol['theta1_deg'] or 0.0
    t2 = sol['theta2_deg'] or 0.0
    try:
        positions = facelet_positions_with_morphology(axis, t1, t2)
        f_normals = facelet_outward_normals_with_morphology(axis, t1, t2)
        R_mat, _ = cv2.Rodrigues(sol['rvec'])

        # 逐 facelet 投影中心点
        pts_3d = positions.reshape(-1, 3).astype(np.float64)
        pts_2d, _ = cv2.projectPoints(pts_3d, sol['rvec'], sol['tvec'], K, None)
        pts_2d = pts_2d.reshape(-1, 2)

        for i in range(54):
            n_cam = R_mat @ f_normals[i]
            if float(n_cam[2]) >= -1e-3:
                continue  # 背向相机, 跳过
            cx = int(pts_2d[i, 0]) + offset_x
            cy = int(pts_2d[i, 1]) + offset_y
            if cx < 0 or cy < 0 or cx >= img.shape[1] or cy >= img.shape[0]:
                continue
            # 白色背景 + 黑色文字, 清晰可读
            id_str = str(i)
            (tw, th), _ = cv2.getTextSize(id_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.rectangle(img, (cx - tw//2 - 1, cy - th//2 - 1),
                         (cx + tw//2 + 1, cy + th//2 + 1), (255, 255, 255), -1)
            cv2.putText(img, id_str, (cx - tw//2, cy + th//2),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    except Exception:
        pass


def draw_corner_correspondences(img, obs, sol, K, offset_x=0, offset_y=0):
    """绘制模型角点 ↔ YOLO 角点的匈牙利匹配连线及距离标注.

    Returns:
        list of (yolo_idx, model_corner_name, dist_px, yolo_xy, proj_xy)
    """
    pairs = []
    if sol['rvec'] is None or obs.corners_2d is None or len(obs.corners_2d) == 0:
        return pairs

    yolo_pts = np.asarray(obs.corners_2d, dtype=np.float64)

    axis = sol['axis'] or 'z'
    t1 = sol['theta1_deg'] or 0.0
    t2 = sol['theta2_deg'] or 0.0
    corners_3d = get_dynamic_corners(axis, t1, t2)

    vis_face_set = visible_faces(sol['rvec'])
    vis_idx = []
    for i, name in enumerate(CORNER_NAMES):
        adj = CORNER_ADJACENT_FACES[name]
        if any(f in vis_face_set for f in adj):
            vis_idx.append(i)
    if len(vis_idx) == 0:
        return pairs

    visible_3d = corners_3d[vis_idx]
    proj_2d, _ = cv2.projectPoints(visible_3d, sol['rvec'], sol['tvec'], K, None)
    proj_2d = proj_2d.reshape(-1, 2)

    cost = np.linalg.norm(yolo_pts[:, None, :] - proj_2d[None, :, :], axis=2)
    y_idx, m_local = linear_sum_assignment(cost)

    for yi, mi in zip(y_idx, m_local):
        d = float(cost[yi, mi])
        yx = int(yolo_pts[yi, 0]) + offset_x
        yy = int(yolo_pts[yi, 1]) + offset_y
        mx = int(proj_2d[mi, 0]) + offset_x
        my = int(proj_2d[mi, 1]) + offset_y
        name = CORNER_NAMES[int(vis_idx[mi])]
        pairs.append((int(yi), name, d, (int(yolo_pts[yi, 0]), int(yolo_pts[yi, 1])),
                      (int(proj_2d[mi, 0]), int(proj_2d[mi, 1]))))

        # 颜色按距离编码
        if d < 20:
            line_color = (0, 220, 0)
        elif d < 50:
            line_color = (0, 220, 220)
        else:
            line_color = (0, 0, 255)

        cv2.line(img, (yx, yy), (mx, my), line_color, 2, cv2.LINE_AA)

        # 在中点标注距离
        mid_x = (yx + mx) // 2
        mid_y = (yy + my) // 2
        label = f"{d:.0f}px"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        cv2.rectangle(img, (mid_x - tw // 2 - 2, mid_y - th // 2 - 2),
                     (mid_x + tw // 2 + 2, mid_y + th // 2 + 2), (0, 0, 0), -1)
        cv2.putText(img, label, (mid_x - tw // 2, mid_y + th // 2),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return pairs


def draw_hud(img, lines, x=15, y_start=36, dy=28, font_scale=0.5):
    """在图像左上角绘制多行 HUD."""
    for j, txt in enumerate(lines):
        y = y_start + j * dy
        cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (220, 220, 220), 2, cv2.LINE_AA)


def draw_panel_observed(obs):
    """绘制 Observed 颜色展开图."""
    if obs.colors_array is None:
        blank = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.putText(blank, "No color data", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        return blank
    colors = list(obs.colors_array)
    colors = align_observed_to_standard(colors)
    colors[27:30], colors[33:36] = colors[33:36], colors[27:30]
    return draw_unfolded_net(colors, title=f"Observed (f{obs.frame_id})")


def build_diagnostic(obs, sol, frame_id, K):
    """构建增强诊断图: 标注图 | mask | 线框放大 | cost 对比."""
    H, W = obs.image_bgr.shape[:2]

    # ── Panel 1: 标注图 (左上) ──
    p1 = obs.image_bgr.copy()

    # mask 叠加
    if obs.cube_mask is not None:
        overlay = np.zeros_like(p1)
        overlay[obs.cube_mask > 0] = (80, 120, 255)
        p1 = cv2.addWeighted(p1, 0.78, overlay, 0.22, 0)

    # bbox
    if obs.cube_bbox is not None:
        xb, yb, wb, hb = obs.cube_bbox
        cv2.rectangle(p1, (xb, yb), (xb + wb, yb + hb), (200, 200, 200), 2)

    # 中心点 + 颜色标签
    centers_dict = sol.get('centers_dict', {})
    if obs.centers_2d is not None:
        for i, pt in enumerate(obs.centers_2d.astype(int)):
            cv2.circle(p1, tuple(pt), 10, (0, 0, 0), 3)
            cv2.circle(p1, tuple(pt), 8, (0, 255, 0), 2)
            cv2.circle(p1, tuple(pt), 3, (0, 255, 0), -1)

    if centers_dict:
        for phys_id, pt in centers_dict.items():
            px, py = int(round(pt[0])), int(round(pt[1]))
            face = FACE_NAMES[phys_id]
            cname = COLOR_NAMES[phys_id]
            label = f"{face}({cname})"
            cv2.putText(p1, label, (px + 16, py - 12),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(p1, label, (px + 16, py - 12),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # 角点
    if obs.corners_2d is not None:
        for pt in obs.corners_2d.astype(int):
            cv2.circle(p1, tuple(pt), 10, (0, 0, 0), 3)
            cv2.circle(p1, tuple(pt), 8, (255, 150, 0), 2)
            cv2.circle(p1, tuple(pt), 3, (255, 150, 0), -1)

    # 线框
    draw_wireframe(p1, sol, K, color=(0, 0, 0), thickness=2)
    # facelet ID 标注
    draw_facelet_ids(p1, sol, K, font_scale=0.5)
    # 角点对应关系连线
    corner_pairs = draw_corner_correspondences(p1, obs, sol, K)

    # HUD
    hud = [f"Frame {frame_id}"]
    if sol.get('axis'):
        hud.append(f"Axis={sol['axis']}  t1={sol['theta1_deg']:+.1f}  t2={sol['theta2_deg']:+.1f}")
        hud.append(f"Cost={sol['cost']:.1f}  (c={sol['cost_center']:.1f} v={sol['cost_corner']:.1f} "
                   f"e={sol['cost_edge']:.1f} b={sol['cost_bbox']:.1f})")
    if centers_dict:
        hud.append("Centers: " + ", ".join(
            f"{FACE_NAMES[pid]}=({pt[0]:.0f},{pt[1]:.0f})" for pid, pt in centers_dict.items()))
    n_centers = len(obs.centers_2d) if obs.centers_2d is not None else 0
    n_corners = len(obs.corners_2d) if obs.corners_2d is not None else 0
    hud.append(f"YOLO: {n_centers} centers, {n_corners} corners")
    draw_hud(p1, hud, y_start=36, dy=30, font_scale=0.52)

    # ── Panel 2: 三轴 cost 对比柱状图 ──
    p2 = np.full((H, 500, 3), 50, dtype=np.uint8)
    axis_results = sol.get('axis_results', {})
    if axis_results:
        axes_list = ['x', 'y', 'z']
        costs = [axis_results[a]['cost'] if a in axis_results else 0 for a in axes_list]
        max_cost = max(costs) if max(costs) > 0 else 1

        bar_w = 100
        bar_max_h = H - 160
        base_y = H - 80
        gap = 50
        start_x = (500 - (3 * bar_w + 2 * gap)) // 2

        for i, (a, c) in enumerate(zip(axes_list, costs)):
            x0 = start_x + i * (bar_w + gap)
            bar_h = max(5, int(c / max_cost * bar_max_h))
            # 柱体颜色
            if a == sol.get('axis'):
                bar_color = (80, 200, 80)  # 选中: 绿色
            else:
                bar_color = (120, 120, 120)  # 未选中: 灰色

            cv2.rectangle(p2, (x0, base_y - bar_h), (x0 + bar_w, base_y), bar_color, -1)
            cv2.rectangle(p2, (x0, base_y - bar_h), (x0 + bar_w, base_y), (200, 200, 200), 1)

            # 标签
            label = f"{a}"
            if a in axis_results:
                ar = axis_results[a]
                label = f"{a}\ncost={c:.0f}\nt1={ar['theta1_deg']:+.1f}\nt2={ar['theta2_deg']:+.1f}"
            lines = label.split('\n')
            for li, ln in enumerate(lines):
                ty = base_y + 20 + li * 24
                cv2.putText(p2, ln, (x0 + bar_w // 2 - 40, ty),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)

        title = f"3-Axis Cost (best={sol.get('axis','?')})"
        cv2.putText(p2, title, (start_x, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)
    else:
        cv2.putText(p2, "No axis results", (40, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1, cv2.LINE_AA)

    # ── Panel 3: 线框放大 (仅 bbox 区域裁剪, 无 mask 叠加) ──
    xb, yb, wb, hb = obs.cube_bbox if obs.cube_bbox else (0, 0, W, H)
    margin = 40
    x0_c = max(0, xb - margin)
    y0_c = max(0, yb - margin)
    x1_c = min(W, xb + wb + margin)
    y1_c = min(H, yb + hb + margin)
    p3 = obs.image_bgr[y0_c:y1_c, x0_c:x1_c].copy()

    # 在裁剪图上重绘关键点
    if obs.centers_2d is not None:
        for pt in obs.centers_2d.astype(int):
            cx, cy = pt[0] - x0_c, pt[1] - y0_c
            if 0 <= cx < p3.shape[1] and 0 <= cy < p3.shape[0]:
                cv2.circle(p3, (cx, cy), 6, (0, 255, 0), 2)
                cv2.circle(p3, (cx, cy), 2, (0, 255, 0), -1)

    if obs.corners_2d is not None:
        for pt in obs.corners_2d.astype(int):
            cx, cy = pt[0] - x0_c, pt[1] - y0_c
            if 0 <= cx < p3.shape[1] and 0 <= cy < p3.shape[0]:
                cv2.circle(p3, (cx, cy), 6, (255, 150, 0), 2)
                cv2.circle(p3, (cx, cy), 2, (255, 150, 0), -1)

    # 在裁剪图上重绘线框
    if sol['rvec'] is not None:
        axis = sol['axis'] or 'z'
        t1 = sol['theta1_deg'] or 0.0
        t2 = sol['theta2_deg'] or 0.0
        try:
            edges_3d, normals_3d = model_edges_3d(axis, t1, t2)
            R_mat, _ = cv2.Rodrigues(sol['rvec'])
            n_cam = normals_3d @ R_mat.T
            vis_mask = n_cam[:, 2] < -1e-3
            vis_idx = np.where(vis_mask)[0]
            if len(vis_idx) > 0:
                pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                pts_2d, _ = cv2.projectPoints(pts_3d, sol['rvec'], sol['tvec'], K, None)
                for (p1a, p2a) in pts_2d.reshape(-1, 2, 2).astype(int):
                    c1x, c1y = p1a[0] - x0_c, p1a[1] - y0_c
                    c2x, c2y = p2a[0] - x0_c, p2a[1] - y0_c
                    cv2.line(p3, (c1x, c1y), (c2x, c2y), (0, 255, 255), 2, cv2.LINE_AA)
        except Exception:
            pass

    # 叠加 facelet ID
    draw_facelet_ids(p3, sol, K, offset_x=-x0_c, offset_y=-y0_c, font_scale=0.4)
    # 角点对应关系连线
    draw_corner_correspondences(p3, obs, sol, K, offset_x=-x0_c, offset_y=-y0_c)

    draw_hud(p3, ["Wireframe (zoom)"], y_start=28, dy=26, font_scale=0.5)

    # ── Panel 4: Observed 颜色展开图 ──
    p4 = draw_panel_observed(obs)

    # ── 拼接: p1 在上排, p3 + p4 + p2 在下排 ──
    row_h = min(H, 560)
    p1 = cv2.resize(p1, (int(W * row_h / H), row_h))
    p3 = cv2.resize(p3, (int(p3.shape[1] * row_h / p3.shape[0]), row_h)) if p3.shape[0] > 0 else np.full((row_h, row_h, 3), 50, dtype=np.uint8)
    p4 = cv2.resize(p4, (int(p4.shape[1] * row_h / p4.shape[0]), row_h))
    p2 = cv2.resize(p2, (p2.shape[1], row_h))

    top_row = p1
    bot_row = np.hstack([p3, p4, p2])

    # 宽度对齐
    tw = top_row.shape[1]
    bw = bot_row.shape[1]
    if bw < tw:
        pad = np.full((row_h, tw - bw, 3), 50, dtype=np.uint8)
        bot_row = np.hstack([bot_row, pad])
    elif tw < bw:
        pad = np.full((row_h, bw - tw, 3), 50, dtype=np.uint8)
        top_row = np.hstack([top_row, pad])

    return np.vstack([top_row, bot_row]), corner_pairs


# ── 主流程 ────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {OUT_DIR}")
    print(f"测试帧: {FRAMES_TO_TEST}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"无法打开视频: {VIDEO_PATH}")
        sys.exit(1)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频: {W}x{H}, {total} 帧")

    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    print("加载模型...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25)
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1)
    synthesizer = BitboardSynthesizer(K=K, color_stats_path=MAHAL_PATH)
    print("模型加载完成")

    # 读取所有需要的帧
    max_frame = max(FRAMES_TO_TEST)
    frames_data = {}
    for fid in range(max_frame + 1):
        ret, img = cap.read()
        if ret and fid in FRAMES_TO_TEST:
            frames_data[fid] = img.copy()
    cap.release()

    success_count = 0
    fail_count = 0

    for frame_id in FRAMES_TO_TEST:
        if frame_id not in frames_data:
            print(f"\n{'='*60}\nFrame {frame_id}: 读取失败\n")
            continue

        img_bgr = frames_data[frame_id]
        print(f"\n{'='*60}")
        print(f"Frame {frame_id}")
        print(f"{'='*60}")

        obs = FrameObservation(
            frame_id=frame_id,
            image_bgr=img_bgr,
            image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
        )

        # ── Module A ──
        detector.process(obs)
        if obs.cube_bbox is None:
            print("  FAIL: 未检测到 cube_bbox")
            fail_count += 1
            continue
        xb, yb, wb, hb = obs.cube_bbox
        n_c = len(obs.centers_2d) if obs.centers_2d is not None else 0
        n_v = len(obs.corners_2d) if obs.corners_2d is not None else 0
        print(f"  Module A: bbox=({xb},{yb},{wb},{hb}), centers={n_c}, corners={n_v}")

        # ── Module B ──
        segmenter.process(obs)
        if obs.cube_mask is None and obs.cube_bbox is not None:
            mask = np.zeros((H, W), dtype=np.uint8)
            mask[yb:yb + hb, xb:xb + wb] = 255
            obs.cube_mask = mask

        obs.cube_mask = refine_cube_mask(
            obs.image_bgr, obs.cube_mask, obs.cube_bbox,
            corners_2d=obs.corners_2d,
        )

        # Hough 提取
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
        edges = cv2.Canny(masked_gray, 40, 140)
        inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        edges[inner == 0] = 0
        min_len = max(20, int(min(wb, hb) / 8))
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                                minLineLength=min_len, maxLineGap=12)
        if lines is None:
            hsegs = np.empty((0, 4), dtype=np.int32)
            hbuck = np.array([], dtype=np.int32)
        else:
            hsegs = lines.reshape(-1, 4)
            hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32)
        print(f"  Module B: seg done, Hough={len(hsegs)} 线段")

        # ── Module C: Color-Aware Solver (verbose) ──
        if obs.centers_2d is not None and len(obs.centers_2d) >= 2:
            sol = solve_pose_color_aware(
                obs.centers_2d,
                obs.corners_2d,
                hsegs.astype(np.float64) if len(hsegs) > 0 else None,
                hbuck if len(hbuck) > 0 else None,
                obs.cube_bbox,
                obs.image_bgr,
                K,
                mahal_params_path=MAHAL_PATH,
                w_center=1.0, w_corner=1.0, w_edge=0.0,  # 去掉Hough线段约束
                verbose=True,
            )
        else:
            print(f"  FAIL: centers_2d 不足 2 个")
            sol = {'rvec': None, 'tvec': None, 'axis': None,
                   'theta1_deg': None, 'theta2_deg': None,
                   'cost': float('inf'), 'cost_center': float('inf'),
                   'cost_corner': float('inf'), 'cost_edge': float('inf'),
                   'cost_bbox': float('inf'),
                   'centers_dict': {}, 'axis_results': {}}

        if sol['rvec'] is not None:
            obs.rvec = sol['rvec']
            obs.tvec = sol['tvec']
            obs.axis = sol.get('axis', 'z')
            obs.theta1_deg = sol['theta1_deg']
            obs.theta2_deg = sol['theta2_deg']
            synthesizer.process(obs)
            success_count += 1

            # 打印最终位姿参数
            rv = sol['rvec'].flatten()
            tv = sol['tvec'].flatten()
            print(f"  [final_pose] rvec=({rv[0]:.4f},{rv[1]:.4f},{rv[2]:.4f}) "
                  f"tvec=({tv[0]:.2f},{tv[1]:.2f},{tv[2]:.2f}) "
                  f"axis={sol['axis']} θ=({sol['theta1_deg']:+.1f},{sol['theta2_deg']:+.1f})")
        else:
            fail_count += 1

        # 生成诊断图
        diag, corner_pairs = build_diagnostic(obs, sol, frame_id, K)
        out_path = str(OUT_DIR / f"diag_pose_f{frame_id:04d}.jpg")
        cv2.imwrite(out_path, diag, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if corner_pairs:
            yolo_centroid = np.mean([p[3] for p in corner_pairs], axis=0)
            model_centroid = np.mean([p[4] for p in corner_pairs], axis=0)
            print(f"  [final_corners] {len(corner_pairs)} pairs, "
                  f"质心偏移=({model_centroid[0]-yolo_centroid[0]:.0f},{model_centroid[1]-yolo_centroid[1]:.0f})px:")
            for yi, name, d, yolo_xy, proj_xy in sorted(corner_pairs, key=lambda x: x[2], reverse=True):
                print(f"    YOLO[{yi}] ({yolo_xy[0]},{yolo_xy[1]}) ↔ {name} ({proj_xy[0]},{proj_xy[1]}) dist={d:.0f}px")
        print(f"  诊断图: {out_path}")

    print(f"\n{'='*60}")
    print(f"完成: {success_count} 成功, {fail_count} 失败")
    print(f"输出: {OUT_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
