"""Color-Aware Pose Solver 诊断测试.

对 IMG_1106.MOV 的第 0 帧和第 13 帧运行位姿解算.

用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/rubiks-cube-perception
    python test/module_c_pose/development/solver_lab/test_color_aware_solver.py

输出:
    test/module_c_pose/development/solver_lab/output/color_aware_f0000.jpg
    test/module_c_pose/development/solver_lab/output/color_aware_f0013.jpg
"""

import sys
from pathlib import Path

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from core.shared import refine_cube_mask, camera_matrix
from core.shared.cube_model import (
    facelet_positions_with_morphology,
    facelet_uv_axes_with_morphology,
    project_facelet_polygon,
    FACELET_TO_FACE,
    FACE_NORMALS,
    model_edges_3d,
)
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.geometry_pnp import line_angle_bucket
from core.module_c_pose.geometry_pnp_color import (
    solve_pose_color_aware,
    identify_centers_by_color,
    _load_mahal_params,
    _get_lab_image,
    _mahal_distance,
)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
VIDEO_PATH = "/Users/tcy/Documents/God_s_EyE/Vedio_beam_search.legacy_repo/Vedio_visualization/IMG_1106.MOV"
KP_MODEL = _PROJECT_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _PROJECT_ROOT / "models" / "segmentation" / "seg_best.pt"
OUT_DIR = _PROJECT_ROOT / "test" / "positionSolve" / "output"
FRAMES_TO_TEST = [0, 13]

# WCA 标准色 BGR (用于可视化)
COLOR_BGR = {
    0: (255, 255, 255),  # White
    1: (0, 255, 255),    # Yellow
    2: (0, 255, 0),      # Green
    3: (255, 0, 0),      # Blue
    4: (0, 0, 255),      # Red
    5: (0, 165, 255),    # Orange
    7: (128, 128, 128),  # Unknown gray
}
COLOR_NAMES = {0: "W", 1: "Y", 2: "G", 3: "B", 4: "R", 5: "O", 7: "?"}
FACE_NAMES_ORDER = ['U', 'R', 'F', 'D', 'L', 'B']
FACE_START = {'U': 0, 'R': 9, 'F': 18, 'D': 27, 'L': 36, 'B': 45}


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _kmeans2_lab(data: np.ndarray, max_iter: int = 10) -> np.ndarray:
    """对 (N, D) Lab 数据做 k-means k=2, 返回 labels (0/1)."""
    if len(data) < 2:
        return np.zeros(len(data), dtype=int)
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0) + 1e-6
    c1, c2 = mean - 0.5 * std, mean + 0.5 * std
    for _ in range(max_iter):
        d1 = np.linalg.norm(data - c1, axis=1)
        d2 = np.linalg.norm(data - c2, axis=1)
        labels = (d1 > d2).astype(int)
        mask0 = labels == 0
        mask1 = labels == 1
        if mask0.sum() == 0 or mask1.sum() == 0:
            break
        c1 = np.mean(data[mask0], axis=0)
        c2 = np.mean(data[mask1], axis=0)
    return labels


def sample_facelet_colors(image_bgr, cube_mask, cube_bbox,
                          rvec, tvec, axis, t1, t2, K, mahal_stats):
    """多边形投影采色 (与 bitboard_synthesizer.sample_facelet_masked 逻辑一致).

    流程:
        1. 投影 facelet 多边形到 2D
        2. 计算多边形面积 / bbox 面积比, 过滤过小面片
        3. polygon ∩ cube_mask → 内缩 1px → k-means k=2 取主色
        4. Mahalanobis 可靠度 → 双重置信度 = 几何占比 × 颜色可靠度
        5. 面积不足/置信度过低 → UNKNOWN (7, 灰色)
    """
    positions = facelet_positions_with_morphology(axis, t1, t2)
    uv_axes = facelet_uv_axes_with_morphology(axis, t1, t2)

    R_mat, _ = cv2.Rodrigues(rvec)
    image_lab = _get_lab_image(image_bgr)
    H, W = image_bgr.shape[:2]

    bx, by, bw, bh = cube_bbox
    bbox_area = float(bw * bh)

    MIN_POLYGON_PIXELS = 5
    MIN_AREA_RATIO = 5e-5       # ~25 px² in 500k px² bbox
    MIN_CONFIDENCE = 0.15

    colors = [7] * 54
    confidences = [0.0] * 54

    for i in range(54):
        face = FACELET_TO_FACE[i]
        n_cam = R_mat @ FACE_NORMALS[face]
        if float(n_cam[2]) >= -1e-3:
            continue

        # 1. 投影
        poly = project_facelet_polygon(
            positions[i], uv_axes[i, 0], uv_axes[i, 1], rvec, tvec, K)

        # 2. 面积比
        poly_area = float(cv2.contourArea(poly.astype(np.float32)))
        if bbox_area > 0 and poly_area / bbox_area < MIN_AREA_RATIO:
            continue

        # 3. polygon mask ∩ cube_mask
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [np.int32(poly)], 255)
        if cube_mask is not None:
            mask = cv2.bitwise_and(mask, cube_mask)

        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(mask, kernel, iterations=1)
        rows, cols = np.where(eroded == 255)
        n_total = len(rows)
        if n_total < MIN_POLYGON_PIXELS:
            continue

        pixels_lab = image_lab[rows, cols]

        # 4. k-means k=2 取主色
        labels = _kmeans2_lab(pixels_lab)
        dom_label = 0 if (labels == 0).sum() >= (labels == 1).sum() else 1
        dom_idx = np.where(labels == dom_label)[0]
        median_color = np.median(pixels_lab[dom_idx], axis=0).astype(np.float32)
        geom_conf = float(len(dom_idx)) / float(n_total)

        # 5. Mahalanobis 判定
        best_cid, best_dist = 7, float('inf')
        for cid, st in mahal_stats.items():
            d = _mahal_distance(median_color, st["center"], st["inv_cov"])
            if d < best_dist:
                best_dist = d
                best_cid = int(cid)

        mahal_conf = 1.0
        if best_cid != 7:
            st_best = mahal_stats.get(best_cid)
            if st_best:
                if best_dist <= st_best["radius_90"]:
                    mahal_conf = 1.0
                elif best_dist <= st_best["radius_95"]:
                    mahal_conf = 0.5
                else:
                    mahal_conf = 0.1

        confidence = geom_conf * mahal_conf
        if confidence < MIN_CONFIDENCE:
            continue

        colors[i] = best_cid
        confidences[i] = confidence

    return colors


def draw_unfolded_net_with_ids(colors, title="", facelet_size=52, id_font_scale=0.28):
    """绘制 WCA 标准展开图, 每个面片填色并标注 ID.

    标准布局:
           [U: 0-8]
    [L: 36-44] [F: 18-26] [R: 9-17] [B: 45-53]
           [D: 27-35]
    """
    cs = facelet_size
    gap = 4
    # 3行4列 grid
    rows = 3
    cols = 4
    h_total = rows * (3 * cs + 2 * gap) + (rows - 1) * gap
    w_total = cols * (3 * cs + 2 * gap) + (cols - 1) * gap + 160  # 右侧留白给标题

    img = np.full((h_total, w_total, 3), 60, dtype=np.uint8)

    face_positions = {
        'U': (1, 1),
        'L': (2, 0),
        'F': (2, 1),
        'R': (2, 2),
        'B': (2, 3),
        'D': (3, 1),
    }

    for face in FACE_NAMES_ORDER:
        fr, fc = face_positions[face]
        x0 = fc * (3 * cs + 2 * gap) + gap
        y0 = (fr - 1) * (3 * cs + 2 * gap) + gap
        start = FACE_START[face]

        for local_i in range(9):
            r0 = local_i // 3
            col = local_i % 3
            row = r0
            idx = start + local_i
            cid = colors[idx] if idx < len(colors) else 7
            color = COLOR_BGR.get(cid, (128, 128, 128))

            x1 = x0 + col * cs + col * 1
            y1 = y0 + row * cs + row * 1
            # 色块
            cv2.rectangle(img, (x1, y1), (x1 + cs - 1, y1 + cs - 1), color, -1)
            # 黑色网格线
            cv2.rectangle(img, (x1, y1), (x1 + cs - 1, y1 + cs - 1), (0, 0, 0), 1)

            # ID 标注 (黑色背景 + 白色文字)
            id_str = str(idx)
            (tw, th), _ = cv2.getTextSize(id_str, cv2.FONT_HERSHEY_SIMPLEX, id_font_scale, 1)
            tx = x1 + cs - tw - 2
            ty = y1 + cs - 2
            cv2.rectangle(img, (tx - 1, ty - th - 1), (tx + tw + 1, ty + 1), (0, 0, 0), -1)
            cv2.putText(img, id_str, (tx, ty),
                       cv2.FONT_HERSHEY_SIMPLEX, id_font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        # 面标签
        face_label = f"{face}"
        (fw, fh), _ = cv2.getTextSize(face_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.putText(img, face_label,
                   (x0 + 3 * cs // 2 - fw // 2, y0 - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)

    # 标题
    if title:
        cv2.putText(img, title, (w_total - 150, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    return img


def build_diagnostic_image(obs, sol, mahal_stats, K, frame_id):
    """构建综合诊断图."""
    H, W = obs.image_bgr.shape[:2]

    # --- Panel 1: 原始图 + 关键点 + wireframe (左上) ---
    p1 = obs.image_bgr.copy()

    # 绘制关键点
    if obs.centers_2d is not None:
        centers_dict = sol.get('centers_dict', {})
        for i, pt in enumerate(obs.centers_2d.astype(int)):
            cv2.circle(p1, tuple(pt), 10, (0, 0, 0), 3)
            cv2.circle(p1, tuple(pt), 8, (0, 255, 0), 2)
            cv2.circle(p1, tuple(pt), 3, (0, 255, 0), -1)

    if obs.corners_2d is not None:
        for pt in obs.corners_2d.astype(int):
            cv2.circle(p1, tuple(pt), 10, (0, 0, 0), 3)
            cv2.circle(p1, tuple(pt), 8, (255, 150, 0), 2)
            cv2.circle(p1, tuple(pt), 3, (255, 150, 0), -1)

    # 绘制中心点颜色标签
    if obs.centers_2d is not None and centers_dict:
        for phys_id, pt in centers_dict.items():
            px, py = int(round(pt[0])), int(round(pt[1]))
            face = ['U', 'D', 'F', 'B', 'L', 'R'][phys_id]
            label = f"{face}({COLOR_NAMES[phys_id]})"
            cv2.putText(p1, label, (px + 14, py - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(p1, label, (px + 14, py - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # 绘制 wireframe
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
                edges_2d = pts_2d.reshape(-1, 2, 2)
                for (p1a, p2a) in edges_2d.astype(int):
                    cv2.line(p1, tuple(p1a), tuple(p2a), (0, 0, 0), 2, cv2.LINE_AA)
        except Exception:
            pass

    # bbox
    if obs.cube_bbox is not None:
        xb, yb, wb, hb = obs.cube_bbox
        cv2.rectangle(p1, (xb, yb), (xb + wb, yb + hb), (200, 200, 200), 2)

    # HUD
    hud = [f"Frame {frame_id}"]
    if sol['axis'] is not None:
        hud.append(f"Axis={sol['axis']}  t1={sol['theta1_deg']:+.1f}  t2={sol['theta2_deg']:+.1f}")
        hud.append(f"Cost={sol['cost']:.1f}  (c={sol['cost_center']:.1f} v={sol['cost_corner']:.1f} e={sol['cost_edge']:.1f} b={sol['cost_bbox']:.1f})")
    # 三轴 cost
    axis_results = sol.get('axis_results', {})
    if axis_results:
        costs_str = " | ".join(f"{a}={axis_results[a]['cost']:.0f}" for a in ('x', 'y', 'z') if a in axis_results)
        hud.append(f"Axis costs: {costs_str}")
    for j, txt in enumerate(hud):
        y = 36 + j * 30
        cv2.putText(p1, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 5)
        cv2.putText(p1, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 2)

    # --- Panel 2: Mask 叠加 (右上) ---
    p2 = obs.image_bgr.copy()
    if obs.cube_mask is not None:
        overlay = np.zeros_like(p2)
        overlay[obs.cube_mask > 0] = (80, 120, 255)
        p2 = cv2.addWeighted(p2, 0.75, overlay, 0.25, 0)
    cv2.putText(p2, "Seg Mask", (15, 36),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 5)
    cv2.putText(p2, "Seg Mask", (15, 36),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 2)

    # --- Panel 3: 采色展开图 (底部) ---
    if sol['rvec'] is not None:
        colors = sample_facelet_colors(
            obs.image_bgr, obs.cube_mask, obs.cube_bbox,
            sol['rvec'], sol['tvec'],
            sol['axis'] or 'z', sol['theta1_deg'] or 0.0, sol['theta2_deg'] or 0.0,
            K, mahal_stats,
        )
    else:
        colors = [7] * 54
    p3 = draw_unfolded_net_with_ids(colors, title=f"Frame {frame_id} Colors")

    # --- 拼接 ---
    # 统一宽度
    panel_w = max(p1.shape[1], p2.shape[1], p3.shape[1])
    p1 = cv2.copyMakeBorder(p1, 0, 0, 0, panel_w - p1.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40))
    p2 = cv2.copyMakeBorder(p2, 0, 0, 0, panel_w - p2.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40))
    p3 = cv2.copyMakeBorder(p3, 0, 0, 0, panel_w - p3.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40))

    top_row = np.hstack([p1, p2])

    # 缩放 p3 使宽度匹配
    scale = panel_w * 2 / p3.shape[1]
    p3_h = int(p3.shape[0] * scale)
    p3_w = panel_w * 2
    p3_scaled = cv2.resize(p3, (p3_w, p3_h))

    # 统一 top_row 高度
    return np.vstack([top_row, p3_scaled])


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {OUT_DIR}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"无法打开视频: {VIDEO_PATH}")
        sys.exit(1)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频: {W}x{H}, {fps:.1f}fps, {total} 帧")

    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    print("加载模型...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25)
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1)
    print("模型加载完成")

    # 预加载 mahal 参数
    mahal_path = str(_PROJECT_ROOT / "test" / "color_analysis" / "mahal_params.json")
    mahal_stats = _load_mahal_params(mahal_path)
    print(f"Mahalanobis 参数加载完成: {len(mahal_stats)} 色")

    # 读取所有需要的帧
    max_frame = max(FRAMES_TO_TEST)
    frames_data = {}
    for fid in range(max_frame + 1):
        ret, img = cap.read()
        if ret and fid in FRAMES_TO_TEST:
            frames_data[fid] = img.copy()
    cap.release()

    for frame_id in FRAMES_TO_TEST:
        if frame_id not in frames_data:
            print(f"Frame {frame_id}: 读取失败")
            continue

        img_bgr = frames_data[frame_id]
        H, W = img_bgr.shape[:2]
        print(f"\n{'='*60}")
        print(f"Frame {frame_id}")

        obs = FrameObservation(
            frame_id=frame_id,
            image_bgr=img_bgr,
            image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
        )

        # Module A
        detector.process(obs)
        if obs.cube_bbox is None:
            print("  FAIL: 未检测到 cube_bbox")
            continue
        xb, yb, wb, hb = obs.cube_bbox
        print(f"  cube_bbox: ({xb},{yb},{wb},{hb})")
        print(f"  centers_2d: {len(obs.centers_2d) if obs.centers_2d is not None else 0}")
        print(f"  corners_2d: {len(obs.corners_2d) if obs.corners_2d is not None else 0}")

        # Module B
        segmenter.process(obs)
        if obs.cube_mask is None and obs.cube_bbox is not None:
            mask = np.zeros((H, W), dtype=np.uint8)
            mask[yb:yb + hb, xb:xb + wb] = 255
            obs.cube_mask = mask

        # Mask refine
        obs.cube_mask = refine_cube_mask(
            obs.image_bgr, obs.cube_mask, obs.cube_bbox,
            corners_2d=obs.corners_2d,
        )

        # Hough
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
        edges = cv2.Canny(masked_gray, 40, 140)
        inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        edges[inner == 0] = 0
        min_len = max(20, int(min(wb, hb) / 8))
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=25,
                                minLineLength=min_len, maxLineGap=12)
        if lines is None:
            hsegs = np.empty((0, 4), dtype=np.int32)
            hbuck = np.array([], dtype=np.int32)
        else:
            hsegs = lines.reshape(-1, 4)
            hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32)

        # Module C: Color-aware solver
        if obs.centers_2d is not None and len(obs.centers_2d) >= 2:
            print("  使用 color-aware solver...")
            sol = solve_pose_color_aware(
                obs.centers_2d,
                obs.corners_2d,
                hsegs.astype(np.float64) if len(hsegs) > 0 else None,
                hbuck if len(hbuck) > 0 else None,
                obs.cube_bbox,
                obs.image_bgr,
                K,
                mahal_params_path=mahal_path,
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
            print(f"  SUCCESS: axis={sol['axis']} theta1={sol['theta1_deg']:+.1f} theta2={sol['theta2_deg']:+.1f}")
            print(f"  cost={sol['cost']:.1f} (c={sol['cost_center']:.1f} v={sol['cost_corner']:.1f} e={sol['cost_edge']:.1f} b={sol['cost_bbox']:.1f})")
            axis_costs = sol.get('axis_results', {})
            if axis_costs:
                for a in ('x', 'y', 'z'):
                    if a in axis_costs:
                        ar = axis_costs[a]
                        print(f"    {a}: cost={ar['cost']:.1f} t1={ar['theta1_deg']:+.1f} t2={ar['theta2_deg']:+.1f}")
            centers_dict = sol.get('centers_dict', {})
            print(f"  centers_dict: {dict((k, f'{v[0]:.0f},{v[1]:.0f}') for k, v in centers_dict.items())}")
        else:
            print("  FAIL: pose 求解失败")

        # 生成诊断图
        diag = build_diagnostic_image(obs, sol, mahal_stats, K, frame_id)
        out_path = str(OUT_DIR / f"color_aware_f{frame_id:04d}.jpg")
        cv2.imwrite(out_path, diag, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"  输出: {out_path}")

    print(f"\n完成")


if __name__ == "__main__":
    main()
