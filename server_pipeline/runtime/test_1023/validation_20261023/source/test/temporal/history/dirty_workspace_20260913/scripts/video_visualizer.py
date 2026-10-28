"""视频可视化生成: 左(魔方+识别框) + 中(观测展开图) + 右(黑底白字操作队列).

只处理前 58 帧 (第 59 帧 loss 大, 跳过). 输出 3x 慢速 MP4.
用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/Vedio_beam_search
    python script/video_visualizer.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import time

np.random.seed(42)
try:
    import torch
    torch.manual_seed(42)
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1] / "archive" / "Vedio_beam_search"
PERCEPTION_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PERCEPTION_ROOT))

from core.beam_core.beam_search import (expand_states, score_state,
                                    compute_visible_facelets, align_observed_to_standard,
                                    compute_score_threshold)
from core.beam_core.visualizer import draw_unfolded_net
from core.beam_core.state_sync import parse_scramble
from core.engine.cube_state import CubeStateEngine
from core.types import FrameObservation
from core.utils import refine_cube_mask, camera_matrix
from core.utils.cube_model import model_edges_3d
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.geometry_pnp_color import solve_pose_color_aware

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
VIDEO_PATH = str(PROJECT_ROOT / "Vedio_visualization" / "IMG_1106.MOV")
OUT_PATH = str(PROJECT_ROOT / "output" / "solution_video.mp4")
NUM_FRAMES = 332
SCRAMBLE = "L D L' D' L' F L2 D' L' D' L D L' F'"

KP_MODEL = PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"

# 面板宽度
LEFT_W = 1080
MID_W = 1000
RIGHT_W = 750
BBOX_THICKNESS = 6


def process_frame(frame_id, img_bgr, detector, segmenter, synthesizer, K,
                  mahal_params_path="", rvec0=None, tvec0=None):
    """单帧 A→B→C→D, 返回 (obs, success, rvec, tvec)."""
    H, W = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr, image_gray=img_gray)

    detector.process(obs)
    if obs.cube_bbox is None:
        return obs, False, None, None
    xb, yb, wb, hb = obs.cube_bbox
    if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
        return obs, False, None, None

    segmenter.process(obs)
    if obs.cube_mask is None:
        xb, yb, wb, hb = obs.cube_bbox
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask

    obs.cube_mask = refine_cube_mask(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox,
        corners_2d=obs.corners_2d,
    )

    xb, yb, wb, hb = obs.cube_bbox
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
    edges = cv2.Canny(masked_gray, 40, 140)
    inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edges[inner == 0] = 0
    min_len = max(20, int(min(wb, hb) * 1.0 / 8))
    lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=25,
                            minLineLength=min_len, maxLineGap=12)
    if lines is None:
        hsegs = np.empty((0, 4), dtype=np.int32)
        hbuck = np.array([], dtype=np.int32)
    else:
        hsegs = lines.reshape(-1, 4)
        hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs],
                         dtype=np.int32)

    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d,
        hsegs.astype(np.float64) if len(hsegs) > 0 else None,
        hbuck if len(hbuck) > 0 else None,
        obs.cube_bbox,
        obs.image_bgr, K,
        mahal_params_path=mahal_params_path,
        max_nfev=80,
        rvec0=rvec0,
        tvec0=tvec0,
    )
    if sol['rvec'] is None:
        return obs, False, None, None

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    synthesizer.process(obs)
    return obs, True, sol['rvec'].copy(), sol['tvec'].copy()


def draw_left_panel(obs, K, success, H):
    """左面板: 原图 + 识别框 / keypoints / wireframe. HUD 文字大而粗."""
    img = obs.image_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    if success and obs.cube_bbox is not None:
        xb, yb, wb, hb = obs.cube_bbox
        cv2.rectangle(img, (xb, yb), (xb + wb, yb + hb),
                      (0, 255, 0), BBOX_THICKNESS)

        if obs.cube_mask is not None:
            overlay = np.zeros_like(img)
            overlay[obs.cube_mask > 0] = (80, 120, 255)
            img = cv2.addWeighted(img, 0.8, overlay, 0.2, 0)

        if obs.centers_2d is not None:
            for pt in obs.centers_2d.astype(int):
                cv2.circle(img, tuple(pt), 12, (0, 255, 0), 4)
                cv2.circle(img, tuple(pt), 5, (0, 255, 0), -1)
        if obs.corners_2d is not None:
            for pt in obs.corners_2d.astype(int):
                cv2.circle(img, tuple(pt), 12, (255, 150, 0), 4)
                cv2.circle(img, tuple(pt), 5, (255, 150, 0), -1)

        if obs.rvec is not None:
            try:
                axis = obs.axis or 'z'
                t1 = obs.theta1_deg or 0.0
                t2 = obs.theta2_deg or 0.0
                edges_3d, normals_3d = model_edges_3d(axis, t1, t2)
                R_mat, _ = cv2.Rodrigues(obs.rvec)
                n_cam = normals_3d @ R_mat.T
                vis_mask = n_cam[:, 2] < -1e-3
                vis_idx = np.where(vis_mask)[0]
                if len(vis_idx) > 0:
                    pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                    pts_2d, _ = cv2.projectPoints(pts_3d, obs.rvec, obs.tvec, K, None)
                    edges_2d = pts_2d.reshape(-1, 2, 2)
                    for (p1, p2) in edges_2d.astype(int):
                        cv2.line(img, tuple(p1), tuple(p2), (0, 0, 0), 2, cv2.LINE_AA)
            except Exception:
                pass

    # HUD — 粗体大字
    hud_lines = [f"Frame {obs.frame_id}"]
    if success and obs.theta1_deg is not None:
        hud_lines.append(f"Theta ({obs.theta1_deg:+.1f}, {obs.theta2_deg:+.1f})")
    n_vis = sum(1 for c in obs.colors_array if c != 7) if obs.colors_array else 0
    hud_lines.append(f"Visible {n_vis}/54")

    for j, txt in enumerate(hud_lines):
        y = 65 + j * 55
        cv2.putText(img, txt, (24, y), font, 1.1, (0, 0, 0), 6)
        cv2.putText(img, txt, (24, y), font, 1.1, (220, 220, 220), 3)

    if not success:
        (tw, th), _ = cv2.getTextSize("NO DETECTION", font, 1.6, 5)
        cv2.putText(img, "NO DETECTION", ((LEFT_W - tw) // 2, 260),
                    font, 1.6, (0, 0, 255), 5)

    return img


def draw_mid_panel(obs, H):
    """中间面板: 观测颜色展开图, 宽度自适应, 居中."""
    colors = obs.colors_array if obs.colors_array is not None else [7] * 54
    colors = align_observed_to_standard(list(colors))
    colors[27:30], colors[33:36] = colors[33:36], colors[27:30]

    net = draw_unfolded_net(colors, title=f"Observed (f{obs.frame_id})")

    # 缩放到中间面板宽度, 保持宽高比
    net_h, net_w = net.shape[:2]
    scale = MID_W / net_w
    new_h = int(net_h * scale)
    new_w = MID_W
    net = cv2.resize(net, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    panel = np.full((H, MID_W, 3), 45, dtype=np.uint8)
    y0 = (H - new_h) // 2
    panel[y0:y0 + new_h, :] = net

    return panel


def draw_right_panel(H, move_queue):
    """右面板: 黑底白字粗体, 操作队列大号显示."""
    panel = np.full((H, RIGHT_W, 3), 15, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 标题 — 大号粗体
    title = "Solution"
    (tw, th), _ = cv2.getTextSize(title, font, 1.8, 5)
    cv2.putText(panel, title, ((RIGHT_W - tw) // 2, 70),
                font, 1.8, (255, 255, 255), 5)

    cv2.line(panel, (50, 95), (RIGHT_W - 50, 95), (120, 120, 120), 3)

    # 操作队列 — 加大加粗
    y = 160
    for i, move in enumerate(move_queue):
        text = f"{i + 1}.  {move}"
        cv2.putText(panel, text, (60, y), font, 1.2, (230, 230, 230), 3)
        y += 80

    # 底线 + 最新操作
    if move_queue:
        cv2.line(panel, (50, H - 130), (RIGHT_W - 50, H - 130), (100, 100, 100), 3)
        last_move = f"Latest:  {move_queue[-1]}"
        (tw, th), _ = cv2.getTextSize(last_move, font, 1.6, 5)
        cv2.putText(panel, last_move, ((RIGHT_W - tw) // 2, H - 50),
                    font, 1.6, (0, 255, 0), 5)

    return panel


def main():
    PROJECT_ROOT_RESOLVED = Path(__file__).resolve().parents[1] / "archive" / "Vedio_beam_search"
    OUT_PATH_RESOLVED = str(PROJECT_ROOT_RESOLVED / "output" / "solution_video.mp4")
    Path(OUT_PATH_RESOLVED).parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"无法打开视频: {VIDEO_PATH}")
        sys.exit(1)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out_fps = fps / 3.0
    print(f"视频: {W}x{H}, 原始 {fps:.1f}fps → 输出 {out_fps:.1f}fps (3x)")

    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    print("加载模型...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(
        K=K,
        color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )
    print("模型加载完成")

    print("构建初始状态...")
    current_state = CubeStateEngine.solved()
    for move in parse_scramble(SCRAMBLE):
        current_state.apply_move(move)

    out_w = LEFT_W + MID_W + RIGHT_W
    out_h = H
    print(f"输出画布: {out_w}x{out_h}")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(OUT_PATH_RESOLVED, fourcc, out_fps, (out_w, out_h))
    if not writer.isOpened():
        print(f"无法创建输出视频: {OUT_PATH_RESOLVED}")
        sys.exit(1)

    move_queue = []
    success_count = 0
    fail_count = 0
    _prev_rvec = None
    _prev_tvec = None

    print(f"\n处理帧 0-{NUM_FRAMES - 1}...")
    t_start = time.time()
    for frame_id in range(NUM_FRAMES):
        ret, img_bgr = cap.read()
        if not ret:
            break

        obs, success, cur_rvec, cur_tvec = process_frame(
            frame_id, img_bgr, detector, segmenter, synthesizer, K,
            mahal_params_path=str(COLOR_STATS),
            rvec0=_prev_rvec, tvec0=_prev_tvec)
        if success:
            _prev_rvec = cur_rvec
            _prev_tvec = cur_tvec
        else:
            _prev_rvec = None
            _prev_tvec = None

        if success:
            success_count += 1
            visible = compute_visible_facelets(obs.rvec)
            best_sc = -1.0
            best_act = None
            best_st = None
            for action, candidate_state in expand_states(current_state):
                sc = score_state(candidate_state, obs, visible, red_orange_tolerance=True)
                if sc > best_sc or (sc == best_sc and action is None):
                    best_sc = sc
                    best_st = candidate_state
                    best_act = action
            threshold = compute_score_threshold(
                obs.colors_array if obs.colors_array is not None else [7] * 54)
            if best_st is not None and best_sc >= threshold:
                current_state = best_st
                if best_act is not None and (not move_queue or best_act != move_queue[-1]):
                    move_queue.append(best_act)
                    print(f"  Frame {frame_id}: + {best_act}  (score={best_sc:.1f} th={threshold:.1f})")
        else:
            fail_count += 1

        left = draw_left_panel(obs, K, success, H)
        mid = draw_mid_panel(obs, H)
        right = draw_right_panel(H, move_queue)
        frame_out = np.hstack([left, mid, right])
        writer.write(frame_out)

        if frame_id % 10 == 0 or frame_id == NUM_FRAMES - 1:
            elapsed = time.time() - t_start
            fps_avg = (frame_id + 1) / elapsed if elapsed > 0 else 0
            eta = (NUM_FRAMES - frame_id - 1) / fps_avg if fps_avg > 0 else 0
            print(f"  frame {frame_id}/{NUM_FRAMES} | ok={success_count} fail={fail_count} | {fps_avg:.2f} fps | ETA {eta:.0f}s")

    cap.release()
    writer.release()

    print(f"\n完成: {success_count} 帧成功, {fail_count} 帧失败")
    elapsed_total = time.time() - t_start
    print(f"总耗时: {elapsed_total:.1f}s (平均 {NUM_FRAMES/elapsed_total:.2f} fps)")
    print(f"操作队列: {' '.join(move_queue) if move_queue else '(空)'}")
    print(f"输出: {OUT_PATH_RESOLVED}")


if __name__ == "__main__":
    main()
