"""最终可视化视频: 三面板布局.

左: 原始视频
中上: 视频 + keypoints + 线框
中下: 最新展开图 (缓存, 无 PKL 帧时保持不变)
右: 解法路径动画 (命中帧更新)

用法:
    /opt/anaconda3/envs/cube_visualization/bin/python3 \
        Vedio_beam_search/script/video_final_visualizer.py
"""

import sys
import re
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import cv2

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from core.utils import (
    camera_matrix, model_edges_3d, FACELET_TO_FACE,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon, visible_faces, FACE_NORMALS,
)
from beam_core.visualizer import draw_unfolded_net, COLOR_BGR, FACE_NAMES
from beam_core.beam_search import (
    align_observed_to_standard, swap_d_rows, UNKNOWN,
    GEO_FACE_OF_CENTER, FACE_START as GEO_FACE_START,
    VIRT_COLOR_TO_FACE,
)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
VIDEO_PATH = str(_ROOT.parent / "finaltest.MOV")
PKL_DIR = _ROOT / "Vedio_beam_search" / "output" / "test3"
LOG_DIR = _ROOT / "Vedio_beam_search" / "log"
OUT_PATH = str(PKL_DIR / "final_visualization.mp4")

# 面板尺寸
VIDEO_W, VIDEO_H = 640, 360       # 视频缩放尺寸
NET_ROW_H = 400                    # 展开图行高
GAP = 8                            # Center 上下行间距
RIGHT_MARGIN = 40                  # 右面板文字左右边距

PANEL_W = VIDEO_W                  # 所有列同宽
LEFT_W = PANEL_W
CENTER_W = PANEL_W
RIGHT_W = PANEL_W

# 原始相机内参 (与 beam_search_preprocess.py 一致)
K_ORIG = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)

# 6 个中心面元的 body-frame 索引
CENTER_FACELET_IDX = [4, 13, 22, 31, 40, 49]

# Center 面板总高 = 视频行 + 间距 + 展开图行
CENTER_H = VIDEO_H + GAP + NET_ROW_H
CANVAS_W = LEFT_W + CENTER_W + RIGHT_W   # 1920
CANVAS_H = CENTER_H                       # 768

OUT_FPS = 58.38 / 3    # 3x 慢动作

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("video_final")

# ---------------------------------------------------------------------------
# 日志解析
# ---------------------------------------------------------------------------

HIT_LINE_RE = re.compile(r"f\s*(?P<frame>\d+)\s+✓")
PATH_RE = re.compile(r"shortest=(?P<path>.*)$")


def parse_log(log_path: Path) -> Dict[int, str]:
    """解析束搜索日志, 返回 {frame_id: shortest_path_str}.

    hit 行格式: f{frame}  ✓  gap=...
    下一行:    ... shortest={path}
    """
    hits: Dict[int, str] = {}
    pending_frame: Optional[int] = None
    with open(log_path, 'r') as f:
        for line in f:
            m_hit = HIT_LINE_RE.search(line)
            if m_hit:
                pending_frame = int(m_hit.group("frame"))
                continue
            if pending_frame is not None:
                m_path = PATH_RE.search(line)
                if m_path:
                    path = m_path.group("path").strip()
                    hits[pending_frame] = path
                pending_frame = None
    logger.info(f"解析日志: {len(hits)} 个命中帧")
    return hits


# ---------------------------------------------------------------------------
# PKL 加载 (复用 beam_search_hierarchical 的 Kabsch 对齐逻辑)
# ---------------------------------------------------------------------------

def load_pkl(frame_id: int):
    """加载 pkl, 返回 Kabsch 对齐后的 (target, rvec, tvec, centers_2d, corners_2d)."""
    pkl_path = PKL_DIR / f"f{frame_id}_data.pkl"
    if not pkl_path.exists():
        return None

    with open(pkl_path, 'rb') as f:
        obs = pickle.load(f)

    colors = list(obs['colors_array'])
    rvec = obs.get('rvec')
    if rvec is not None:
        rvec = rvec.copy()
    tvec = obs.get('tvec')
    if tvec is not None:
        tvec = tvec.copy()
    centers = obs.get('centers_2d')
    if centers is not None:
        centers = centers.copy()
    corners = obs.get('corners_2d')
    if corners is not None:
        corners = corners.copy()
    axis = obs.get('axis', 'z')
    theta1_deg = obs.get('theta1_deg', 0.0)
    theta2_deg = obs.get('theta2_deg', 0.0)

    # Kabsch 对齐: geometry → WCA standard
    geo_to_std: Dict[str, str] = {}
    for center_idx, geo_face in GEO_FACE_OF_CENTER.items():
        oc = colors[center_idx]
        if oc == UNKNOWN:
            continue
        std_face = VIRT_COLOR_TO_FACE.get(oc)
        if std_face is not None:
            geo_to_std[geo_face] = std_face

    aligned = swap_d_rows(align_observed_to_standard(colors))
    target = np.array(aligned, dtype=np.uint8)

    return {
        'target': target,
        'colors_array': np.array(colors, dtype=np.uint8),
        'rvec': rvec,
        'tvec': tvec,
        'centers_2d': centers,
        'corners_2d': corners,
        'axis': axis,
        'theta1_deg': theta1_deg,
        'theta2_deg': theta2_deg,
    }


def draw_net(target: np.ndarray, title: str = "") -> np.ndarray:
    """绘制展开图, 返回 BGR 图像."""
    colors = list(target)
    img = draw_unfolded_net(colors, title=title)
    return img


# ---------------------------------------------------------------------------
# 面板绘制
# ---------------------------------------------------------------------------

def draw_left_panel(frame_bgr: np.ndarray) -> np.ndarray:
    """左面板: 缩放视频, 无标注."""
    scaled = cv2.resize(frame_bgr, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_LANCZOS4)
    return scaled


def draw_center_top(frame_bgr: np.ndarray, pkl_data: dict,
                    frame_id: int) -> np.ndarray:
    """中上面板: 缩放视频 + 面块颜色 + keypoints(彩色+标签) + 线框."""
    H_orig, W_orig = frame_bgr.shape[:2]
    scaled = cv2.resize(frame_bgr, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_LANCZOS4)

    if pkl_data is None:
        cv2.putText(scaled, f"f{frame_id}", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return scaled

    scale_x = VIDEO_W / W_orig
    scale_y = VIDEO_H / H_orig

    rvec = pkl_data.get('rvec')
    tvec = pkl_data.get('tvec')
    colors_array = pkl_data.get('colors_array')
    axis = pkl_data.get('axis', 'z')
    theta1_deg = pkl_data.get('theta1_deg', 0.0)
    theta2_deg = pkl_data.get('theta2_deg', 0.0)

    # ── 1. 面块颜色叠加 (半透明) ──
    if rvec is not None and colors_array is not None:
        try:
            positions = facelet_positions_with_morphology(axis, theta1_deg, theta2_deg)
            uv = facelet_uv_axes_with_morphology(axis, theta1_deg, theta2_deg)
            R_mat, _ = cv2.Rodrigues(rvec)
            vis_faces_set = visible_faces(rvec)
            overlay = scaled.copy()
            for i in range(54):
                face = FACELET_TO_FACE[i]
                if face not in vis_faces_set:
                    continue
                n_cam = R_mat @ FACE_NORMALS[face]
                if n_cam[2] >= -1e-3:
                    continue
                poly = project_facelet_polygon(
                    positions[i], uv[i, 0], uv[i, 1], rvec, tvec, K_ORIG)
                if poly is None:
                    continue
                poly[:, 0] *= scale_x
                poly[:, 1] *= scale_y
                cid = int(colors_array[i])
                bgr = COLOR_BGR.get(cid, (100, 100, 100))
                cv2.fillPoly(overlay, [np.int32(poly)], bgr)
            cv2.addWeighted(overlay, 0.35, scaled, 0.65, 0, scaled)
        except Exception:
            pass

    # ── 2. 中心关键点 (彩色圆 + 面标签) ──
    centers = pkl_data.get('centers_2d')
    if centers is not None and colors_array is not None:
        for i, idx in enumerate(CENTER_FACELET_IDX):
            if i < len(centers):
                pt = centers[i]
                px, py = int(pt[0] * scale_x), int(pt[1] * scale_y)
                cid = int(colors_array[idx])
                bgr = COLOR_BGR.get(cid, (100, 100, 100))
                cv2.circle(scaled, (px, py), 10, (0, 0, 0), 2)
                cv2.circle(scaled, (px, py), 8, bgr, -1)
                label = FACE_NAMES[i]
                cv2.putText(scaled, label, (px - 7, py + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.putText(scaled, label, (px - 7, py + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # ── 3. 角点关键点 (菱形) ──
    corners = pkl_data.get('corners_2d')
    if corners is not None:
        for pt in corners:
            px, py = int(pt[0] * scale_x), int(pt[1] * scale_y)
            cv2.drawMarker(scaled, (px, py), (0, 255, 255),
                           cv2.MARKER_DIAMOND, 10, 2)
            cv2.drawMarker(scaled, (px, py), (0, 180, 180),
                           cv2.MARKER_DIAMOND, 7, 2)

    # ── 4. 线框 (正确 K 矩阵 + 形态学参数) ──
    if rvec is not None and tvec is not None:
        try:
            edges_3d, normals_3d = model_edges_3d(axis, theta1_deg, theta2_deg)
            R_mat, _ = cv2.Rodrigues(rvec)
            n_cam = normals_3d @ R_mat.T
            vis_mask = n_cam[:, 2] < -1e-3
            vis_idx = np.where(vis_mask)[0]
            if len(vis_idx) > 0:
                pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K_ORIG, None)
                pts_2d = pts_2d.reshape(-1, 2)
                pts_2d[:, 0] *= scale_x
                pts_2d[:, 1] *= scale_y
                edges_2d = pts_2d.reshape(-1, 2, 2)
                for (p1, p2) in edges_2d.astype(int):
                    cv2.line(scaled, tuple(p1), tuple(p2), (0, 0, 0), 2, cv2.LINE_AA)
        except Exception:
            pass

    # ── 5. HUD ──
    cv2.putText(scaled, f"f{frame_id}", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return scaled


def draw_center_bottom(net_img: np.ndarray) -> np.ndarray:
    """中下面板: 展开图居中."""
    panel = np.full((NET_ROW_H, CENTER_W, 3), 20, dtype=np.uint8)
    if net_img is None:
        return panel

    h, w = net_img.shape[:2]
    scale = min(CENTER_W / w, NET_ROW_H / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    scaled = cv2.resize(net_img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    y0 = (NET_ROW_H - new_h) // 2
    x0 = (CENTER_W - new_w) // 2
    panel[y0:y0 + new_h, x0:x0 + new_w] = scaled
    return panel


def draw_right_panel(hit_count: int, total_hits: int,
                     moves: List[str], prev_moves: List[str]) -> np.ndarray:
    """右面板: 解法路径, 最新动作高亮."""
    panel = np.full((CANVAS_H, RIGHT_W, 3), 15, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 标题
    title = f"Solution: {hit_count}/{total_hits} hits | {len(moves)} moves"
    (tw, th), _ = cv2.getTextSize(title, font, 0.7, 2)
    cv2.putText(panel, title, ((RIGHT_W - tw) // 2, 35),
                font, 0.7, (200, 200, 200), 2)
    cv2.line(panel, (RIGHT_MARGIN, 50), (RIGHT_W - RIGHT_MARGIN, 50),
             (80, 80, 80), 1)

    # 路径排版: 每行 8 个动作
    y = 80
    line_w = 0
    line = ""
    n_prev = len(prev_moves)

    for i, move in enumerate(moves):
        line += move + " "
        line_w += 1
        if line_w >= 8 or i == len(moves) - 1:
            # 判断此行是否有新动作
            color = (220, 220, 220)  # 默认白色
            first_new_in_line = -1
            line_tokens = line.strip().split()
            for j, tok in enumerate(line_tokens):
                global_idx = i - line_w + 1 + j
                if global_idx >= n_prev:
                    first_new_in_line = j
                    break

            if first_new_in_line >= 0:
                # 分离旧/新动作, 拼接渲染
                old_part = " ".join(line_tokens[:first_new_in_line]) + (" " if first_new_in_line > 0 else "")
                new_part = " ".join(line_tokens[first_new_in_line:])
                # 先画旧动作
                if old_part.strip():
                    (tw_old, _), _ = cv2.getTextSize(old_part, font, 0.55, 2)
                    cv2.putText(panel, old_part, (RIGHT_MARGIN, y),
                                font, 0.55, (180, 180, 180), 2)
                    x_offset = RIGHT_MARGIN + tw_old
                else:
                    x_offset = RIGHT_MARGIN
                # 再画新动作 (绿色)
                cv2.putText(panel, new_part, (x_offset, y),
                            font, 0.55, (0, 220, 100), 2)
            else:
                cv2.putText(panel, line, (RIGHT_MARGIN, y),
                            font, 0.55, (180, 180, 180), 2)

            y += 28
            line = ""
            line_w = 0

    return panel


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    # ── 1. 找最新日志 ──
    log_files = sorted(LOG_DIR.glob("hierarchical_beam_*.log"),
                       key=lambda p: p.stat().st_mtime)
    if not log_files:
        logger.error("找不到束搜索日志")
        return
    log_path = log_files[-1]
    logger.info(f"日志: {log_path}")

    hits = parse_log(log_path)
    total_hits = len(hits)

    # ── 2. 加载 PKL 帧索引 ──
    frame_index_path = PKL_DIR / "frame_index.txt"
    with open(frame_index_path, 'r') as f:
        pkl_frames = sorted(int(x) for x in f.read().strip().split(','))
    pkl_set = set(pkl_frames)
    logger.info(f"PKL 帧: {len(pkl_frames)} 帧, 范围 [{min(pkl_frames)}, {max(pkl_frames)}]")

    # ── 3. 预加载所有 PKL 数据 ──
    logger.info("预加载 PKL 数据...")
    pkl_cache: Dict[int, dict] = {}
    for fid in pkl_frames:
        data = load_pkl(fid)
        if data is not None:
            pkl_cache[fid] = data
    logger.info(f"  已加载 {len(pkl_cache)} 帧")

    # ── 4. 打开视频 ──
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        logger.error(f"无法打开视频: {VIDEO_PATH}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    logger.info(f"视频: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, "
                f"{fps:.2f}fps, {total_frames} 帧")

    # ── 5. 初始化 writer ──
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(OUT_PATH, fourcc, OUT_FPS, (CANVAS_W, CANVAS_H))
    logger.info(f"输出: {CANVAS_W}x{CANVAS_H}, {OUT_FPS:.2f}fps → {OUT_PATH}")

    # ── 6. 逐帧处理 ──
    cached_net_img: Optional[np.ndarray] = None
    current_moves: List[str] = []
    prev_moves: List[str] = []
    hit_count = 0
    frame_idx = 0

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        pkl_data = pkl_cache.get(frame_idx)
        is_hit_frame = frame_idx in hits

        # ── Left ──
        left = draw_left_panel(frame_bgr)

        # ── Center top ──
        center_top = draw_center_top(frame_bgr, pkl_data, frame_idx)

        # ── Center bottom ──
        if pkl_data is not None:
            cached_net_img = draw_net(pkl_data['target'], title=f"f{frame_idx}")
        center_bottom = draw_center_bottom(cached_net_img)

        # ── Center assembly ──
        center = np.full((CENTER_H, CENTER_W, 3), 20, dtype=np.uint8)
        center[0:VIDEO_H, :] = center_top
        # 分隔线
        cv2.line(center, (0, VIDEO_H + GAP // 2),
                 (CENTER_W, VIDEO_H + GAP // 2), (50, 50, 50), 2)
        center[VIDEO_H + GAP:, :] = center_bottom

        # ── Right ──
        if is_hit_frame:
            hit_count += 1
            prev_moves = list(current_moves)
            path_str = hits[frame_idx]
            current_moves = [m for m in path_str.split() if m != 'None']
            logger.info(f"  f{frame_idx} 命中 #{hit_count}: {len(current_moves)} moves")

        right = draw_right_panel(hit_count, total_hits, current_moves, prev_moves)

        # ── Left panel filler ──
        left_panel = np.full((CANVAS_H, LEFT_W, 3), 10, dtype=np.uint8)
        y0 = (CANVAS_H - VIDEO_H) // 2  # 居中
        left_panel[y0:y0 + VIDEO_H, :] = left

        # ── 组装 ──
        canvas = np.hstack([left_panel, center, right])
        writer.write(canvas)

        frame_idx += 1

        if frame_idx % 100 == 0:
            logger.info(f"  进度: {frame_idx}/{total_frames}")

    cap.release()
    writer.release()
    logger.info(f"完成! 共 {frame_idx} 帧 → {OUT_PATH}")


if __name__ == "__main__":
    main()
