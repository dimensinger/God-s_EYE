"""逐帧诊断图生成: 对视频前N帧生成四合一诊断图.

用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/Vedio_beam_search
    python script/diagnose_frames.py

输出:
    output/diag_frames/  每帧一张诊断图 (原始 | 标注 | 观测展开图 | 最佳候选展开图)
"""

import sys
from pathlib import Path

import cv2
import numpy as np

np.random.seed(42)
try:
    import torch
    torch.manual_seed(42)
except ImportError:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_ROOT = Path(__file__).resolve().parents[2] / "rubiks-cube-perception"

sys.path.insert(0, str(PERCEPTION_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from beam_core.visualizer import draw_unfolded_net, COLOR_BGR, COLOR_NAMES, FACE_NAMES, FACE_RANGES
from beam_core.beam_search import (expand_states, score_state,
                                     compute_visible_facelets, align_observed_to_standard)
from beam_core.state_sync import parse_scramble
from engine.cube_state import CubeStateEngine
from core.types import FrameObservation
from core.utils import refine_cube_mask, camera_matrix
from core.utils.cube_model import (
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon, visible_faces, model_edges_3d,
    FACELET_TO_FACE, FACE_NORMALS,
)
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.geometry_pnp_color import solve_pose_color_aware

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
VIDEO_PATH = str(PROJECT_ROOT / "Vedio_visualization" / "IMG_1106.MOV")
OUT_DIR = PROJECT_ROOT / "output" / "diag_frames"
NUM_FRAMES = 332  # 全部帧
SCRAMBLE = "L D L' D' L' F L2 D' L' D' L D L' F'"

KP_MODEL = PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"


def process_frame(frame_id, img_bgr, detector, segmenter, synthesizer, K,
                   mahal_params_path="", rvec0=None, tvec0=None):
    """对单帧运行 A→B→C→D, 返回 (obs, rvec, tvec)."""
    H, W = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr, image_gray=img_gray)

    # Module A
    detector.process(obs)
    if obs.cube_bbox is None:
        return obs, None, None
    xb, yb, wb, hb = obs.cube_bbox
    if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
        return obs, None, None

    # Module B
    segmenter.process(obs)
    if obs.cube_mask is None:
        if obs.cube_bbox is not None:
            xb, yb, wb, hb = obs.cube_bbox
            mask = np.zeros((H, W), dtype=np.uint8)
            mask[yb:yb + hb, xb:xb + wb] = 255
            obs.cube_mask = mask
        else:
            return obs, None, None

    # Mask refine
    obs.cube_mask = refine_cube_mask(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox,
        corners_2d=obs.corners_2d,
    )

    # Hough lines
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

    # Module C: Pose (颜色感知 solver + 帧间位姿传递)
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
        return obs, None, None

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    # Module D: Color extraction
    synthesizer.process(obs)

    return obs, sol['rvec'].copy(), sol['tvec'].copy()


def draw_panel_orig(obs):
    """面板1: 原始图."""
    return obs.image_bgr.copy()


def draw_panel_annotated(obs, K):
    """面板2: 原始图 + wireframe + keypoints + mask overlay."""
    H, W = obs.image_bgr.shape[:2]
    img = obs.image_bgr.copy()

    # --- mask 半透明叠加 ---
    if obs.cube_mask is not None:
        overlay = np.zeros_like(img)
        overlay[obs.cube_mask > 0] = (80, 120, 255)
        img = cv2.addWeighted(img, 0.8, overlay, 0.2, 0)

    # --- cube_bbox ---
    if obs.cube_bbox is not None:
        xb, yb, wb, hb = obs.cube_bbox
        cv2.rectangle(img, (xb, yb), (xb + wb, yb + hb), (200, 200, 200), 2)

    # --- keypoints: centers (绿色圈), corners (蓝色圈) ---
    if obs.centers_2d is not None:
        for pt in obs.centers_2d.astype(int):
            cv2.circle(img, tuple(pt), 8, (0, 255, 0), 2)
            cv2.circle(img, tuple(pt), 3, (0, 255, 0), -1)

    if obs.corners_2d is not None:
        for pt in obs.corners_2d.astype(int):
            cv2.circle(img, tuple(pt), 8, (255, 150, 0), 2)
            cv2.circle(img, tuple(pt), 3, (255, 150, 0), -1)

    # --- 3D wireframe 投影 ---
    if obs.rvec is not None:
        axis = obs.axis or 'z'
        t1 = obs.theta1_deg or 0.0
        t2 = obs.theta2_deg or 0.0
        try:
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
                    cv2.line(img, tuple(p1), tuple(p2), (0, 0, 0), 1, cv2.LINE_AA)
        except Exception:
            pass

    # --- HUD: frame_id, theta ---
    hud_lines = [f"frame={obs.frame_id}"]
    if obs.theta1_deg is not None:
        hud_lines.append(f"theta=({obs.theta1_deg:+.1f},{obs.theta2_deg:+.1f})")
    n_vis = sum(1 for c in obs.colors_array if c != 7) if obs.colors_array else 0
    hud_lines.append(f"visible={n_vis}/54")

    for j, txt in enumerate(hud_lines):
        y = 40 + j * 32
        cv2.putText(img, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 220), 2)

    return img


def draw_panel_unfolded(obs):
    """面板3: 观测颜色展开图 (WCA 标准布局: 中心颜色定面)."""
    colors = obs.colors_array if obs.colors_array is not None else [7] * 54
    colors = align_observed_to_standard(colors)
    # D face convention fix: 3D model row0=B-adjacent, engine row0=F-adjacent
    colors = list(colors)
    colors[27:30], colors[33:36] = colors[33:36], colors[27:30]
    title = f"Observed Colors (frame {obs.frame_id})"
    return draw_unfolded_net(colors, title=title)


def draw_panel_best_candidate(obs, current_state):
    """面板4: 13个候选状态中得分最高的完整展开图."""
    if obs.rvec is None:
        blank = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.putText(blank, "No pose", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return blank

    visible = compute_visible_facelets(obs.rvec)
    best_action = None
    best_state = None
    best_score = -1

    for action, candidate_state in expand_states(current_state):
        sc = score_state(candidate_state, obs, visible)
        # 平分时优先 None
        if sc > best_score or (sc == best_score and action is None):
            best_score = sc
            best_action = action
            best_state = candidate_state

    if best_state is None:
        blank = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.putText(blank, "No candidates", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return blank

    colors = best_state.get_all_facelets()
    colors = align_observed_to_standard(colors)
    action_str = best_action if best_action else "None"
    title = f"Best Candidate: {action_str} (score={best_score:.0f})"
    return draw_unfolded_net(colors, title=title)


def build_diagnostic(obs, K, current_state=None, panel_h=720):
    """构建四合一诊断图: [原始 | 标注 | 观测展开图 | 最佳候选] 水平拼接."""
    p1 = draw_panel_orig(obs)
    p2 = draw_panel_annotated(obs, K)
    p3 = draw_panel_unfolded(obs)
    p4 = draw_panel_best_candidate(obs, current_state) if current_state is not None else p3

    # 统一高度
    def resize_to_h(img, h):
        H, W = img.shape[:2]
        new_w = int(W * h / H)
        return cv2.resize(img, (new_w, h))

    p1 = resize_to_h(p1, panel_h)
    p2 = resize_to_h(p2, panel_h)
    p3 = resize_to_h(p3, panel_h)
    p4 = resize_to_h(p4, panel_h)

    return np.hstack([p1, p2, p3, p4])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {OUT_DIR}")

    # 加载视频
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"无法打开视频: {VIDEO_PATH}")
        sys.exit(1)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频: {W}x{H}, {fps:.1f}fps, {total}帧")

    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    # 加载模型
    print("加载模型...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(
        K=K,
        color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )
    print("模型加载完成")

    # 构建初始状态 (必须从复原态开始打乱, 否则全白)
    print("构建初始状态...")
    current_state = CubeStateEngine.solved()
    for move in parse_scramble(SCRAMBLE):
        current_state.apply_move(move)
    print(f"  打乱: {SCRAMBLE}")

    # 处理前 N 帧
    success_count = 0
    fail_count = 0
    _prev_rvec = None
    _prev_tvec = None

    for frame_id in range(NUM_FRAMES):
        ret, img_bgr = cap.read()
        if not ret:
            break

        print(f"Frame {frame_id}...", end=" ", flush=True)

        obs, cur_rvec, cur_tvec = process_frame(
            frame_id, img_bgr, detector, segmenter, synthesizer, K,
            mahal_params_path=str(COLOR_STATS),
            rvec0=_prev_rvec, tvec0=_prev_tvec)
        if cur_rvec is not None:
            _prev_rvec = cur_rvec
            _prev_tvec = cur_tvec
        else:
            _prev_rvec = None
            _prev_tvec = None

        if obs.rvec is None or obs.colors_array is None:
            fail_count += 1
            print("FAIL (no pose/colors)")
            p1 = img_bgr.copy()
            H_p1, W_p1 = p1.shape[:2]
            panel_h = 720
            p1 = cv2.resize(p1, (int(W_p1 * panel_h / H_p1), panel_h))

            fail_img = np.full((panel_h, 480, 3), 50, dtype=np.uint8)
            cv2.putText(fail_img, f"Frame {frame_id}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(fail_img, "Perception FAILED", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 255), 1)

            diag = np.hstack([p1, fail_img, fail_img, fail_img])
        else:
            success_count += 1
            diag = build_diagnostic(obs, K, current_state=current_state, panel_h=540)

            # 贪心追踪: 从当前状态展开13个候选, 选最佳作为下一帧的当前状态
            visible = compute_visible_facelets(obs.rvec)
            best_sc = -1
            best_st = None
            best_act = None
            for action, candidate_state in expand_states(current_state):
                sc = score_state(candidate_state, obs, visible)
                if sc > best_sc or (sc == best_sc and action is None):
                    best_sc = sc
                    best_st = candidate_state
                    best_act = action
            if best_st is not None:
                current_state = best_st
                print(f"best={best_act if best_act else 'None'} score={best_sc:.0f}", end=" ")

        out_path = str(OUT_DIR / f"diag_f{frame_id:04d}.jpg")
        cv2.imwrite(out_path, diag, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        print(f"OK")

    cap.release()

    print(f"\n完成: {success_count} 帧成功, {fail_count} 帧失败")


if __name__ == "__main__":
    main()
