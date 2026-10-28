# 历史诊断：旧检测器/旧姿态流程，仅用于复现实验。当前主管线统一使用run.py。
"""finaltest.MOV 束搜索 — step1: 集成 RedOrangeClassifier 后的完整测试.

用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/rubiks-cube-perception
    python test/pipeline/integration/final_video/step1_run.py
"""

import sys
import time
from pathlib import Path
import json

import cv2
import numpy as np

np.random.seed(42)
try:
    import torch
    torch.manual_seed(42)
except ImportError:
    pass

PERCEPTION_ROOT = Path(__file__).resolve().parents[5]
PROJECT_ROOT = PERCEPTION_ROOT
sys.path.insert(0, str(PERCEPTION_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from core.temporal.beam_core.visualizer import draw_unfolded_net
from core.temporal.beam_core.beam_search import (expand_states, score_state,
                                    compute_visible_facelets, align_observed_to_standard,
                                    compute_score_threshold)
from core.temporal.beam_core.state_sync import parse_scramble
from core.temporal.engine.cube_state import CubeStateEngine
from core.pipeline.observation import FrameObservation
from core.shared import refine_cube_mask, camera_matrix
from core.shared.cube_model import model_edges_3d
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_d_state.bitboard_synthesizer import (
    BitboardSynthesizer, _CENTER_IDX_TO_FACE,
    LAB_WEIGHTS, _NON_ANCHOR_COLORS, _mahal_distance,
)
from core.module_c_pose.geometry_pnp import line_angle_bucket
from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware

# ── 配置 ──────────────────────────────────────────────────────────────
VIDEO_PATH = "/Users/tcy/Documents/God_s_EyE/finaltest.MOV"
OUT_DIR = PERCEPTION_ROOT / "test" / "finaltest" / "step1"
SCRAMBLE = "L2 U B2 D' F2 D B2 D2 L' F' L B D2 F2 U' B2 D' F2 D'"

KP_MODEL = PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = PERCEPTION_ROOT / "test" / "module_d_state" / "development" / "color_analysis" / "mahal_params.json"

COLOR_NAMES_ZH = {0: "白", 1: "黄", 2: "绿", 3: "蓝", 4: "红", 5: "橙", 7: "?"}
FACE_IDX_NAMES = {0: "U", 1: "R", 2: "F", 3: "D", 4: "L", 5: "B"}


def process_frame(frame_id, img_bgr, detector, segmenter, synthesizer, K,
                  mahal_params_path="", rvec0=None, tvec0=None):
    H, W = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr, image_gray=img_gray)

    detector.process(obs)
    if obs.cube_bbox is None:
        return obs, None, None
    xb, yb, wb, hb = obs.cube_bbox
    if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
        return obs, None, None

    segmenter.process(obs)
    if obs.cube_mask is None:
        xb, yb, wb, hb = obs.cube_bbox
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask

    obs.cube_mask = refine_cube_mask(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox, corners_2d=obs.corners_2d)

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
        hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32)

    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d,
        hsegs.astype(np.float64) if len(hsegs) > 0 else None,
        hbuck if len(hbuck) > 0 else None,
        obs.cube_bbox,
        obs.image_bgr, K,
        mahal_params_path=mahal_params_path,
        w_center=1.0, w_corner=1.0,
        max_nfev=80,
        rvec0=rvec0, tvec0=tvec0,
    )
    if sol['rvec'] is None:
        return obs, None, None

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    synthesizer.process(obs)
    return obs, sol['rvec'].copy(), sol['tvec'].copy()


def anchor_summary(obs, synthesizer):
    if not hasattr(synthesizer, 'last_facelets_lab') or synthesizer.last_facelets_lab is None:
        return ""
    lab = synthesizer.last_facelets_lab
    vis = synthesizer.last_vis_mask
    if vis is None:
        return ""
    learned = synthesizer.last_learned_centers
    c2c = synthesizer.last_cluster_to_color
    mahal = synthesizer.mahal_stats

    anchors = {}
    for idx, face in _CENTER_IDX_TO_FACE.items():
        if not vis[idx]:
            continue
        diff = (lab[idx] - learned) * LAB_WEIGHTS
        cluster = int(np.argmin(np.sum(diff ** 2, axis=1)))
        color_id = int(c2c[cluster])
        if color_id in _NON_ANCHOR_COLORS:
            continue
        if mahal is not None and color_id in mahal:
            st = mahal[color_id]
            d = _mahal_distance(lab[idx], st["center"], st["inv_cov"])
            if d > st["radius_90"]:
                continue
        anchors[face] = color_id

    if len(anchors) >= 2:
        from core.module_d_state.bitboard_synthesizer import ALL_ROTATIONS
        consistent = [(l, s) for l, s in ALL_ROTATIONS if all(l[fi] == cid for fi, cid in anchors.items())]
        if len(consistent) == 1:
            parts = [f"{FACE_IDX_NAMES[fi]}={COLOR_NAMES_ZH[c]}" for fi, c in anchors.items()]
            return f"锚点{' '.join(parts)} ✓"
    return f"锚点{len(anchors)}/6"


def draw_panel_orig(obs):
    return obs.image_bgr.copy()


def draw_panel_annotated(obs, K):
    img = obs.image_bgr.copy()
    if obs.cube_mask is not None:
        overlay = np.zeros_like(img)
        overlay[obs.cube_mask > 0] = (80, 120, 255)
        img = cv2.addWeighted(img, 0.8, overlay, 0.2, 0)
    if obs.cube_bbox is not None:
        xb, yb, wb, hb = obs.cube_bbox
        cv2.rectangle(img, (xb, yb), (xb + wb, yb + hb), (200, 200, 200), 2)
    if obs.centers_2d is not None:
        for pt in obs.centers_2d.astype(int):
            cv2.circle(img, tuple(pt), 8, (0, 255, 0), 2)
            cv2.circle(img, tuple(pt), 3, (0, 255, 0), -1)
    if obs.corners_2d is not None:
        for pt in obs.corners_2d.astype(int):
            cv2.circle(img, tuple(pt), 8, (255, 150, 0), 2)
            cv2.circle(img, tuple(pt), 3, (255, 150, 0), -1)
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
                for (p1, p2) in pts_2d.reshape(-1, 2, 2).astype(int):
                    cv2.line(img, tuple(p1), tuple(p2), (0, 0, 0), 1, cv2.LINE_AA)
        except Exception:
            pass
    font = cv2.FONT_HERSHEY_SIMPLEX
    hud = [f"frame={obs.frame_id}"]
    if obs.theta1_deg is not None:
        hud.append(f"theta=({obs.theta1_deg:+.1f},{obs.theta2_deg:+.1f})")
    n_vis = sum(1 for c in obs.colors_array if c != 7) if obs.colors_array else 0
    hud.append(f"visible={n_vis}/54")
    for j, txt in enumerate(hud):
        y = 40 + j * 32
        cv2.putText(img, txt, (15, y), font, 0.7, (0, 0, 0), 4)
        cv2.putText(img, txt, (15, y), font, 0.7, (220, 220, 220), 2)
    return img


def draw_panel_observed(obs):
    colors = list(obs.colors_array) if obs.colors_array is not None else [7] * 54
    colors = align_observed_to_standard(colors)
    colors[27:30], colors[33:36] = colors[33:36], colors[27:30]
    return draw_unfolded_net(colors, title=f"Observed (f{obs.frame_id})")


def draw_panel_candidate(obs, current_state):
    if obs.rvec is None:
        blank = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.putText(blank, "No pose", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return blank, None, None, 0.0, 0.0, False
    visible = compute_visible_facelets(obs.rvec)
    best_sc = -1.0
    best_act = None
    best_st = None
    for action, candidate_state in expand_states(current_state):
        sc = score_state(candidate_state, obs, visible, red_orange_tolerance=True)
        if sc > best_sc or (sc == best_sc and action is None):
            best_sc = sc
            best_act = action
            best_st = candidate_state
    threshold = compute_score_threshold(
        obs.colors_array if obs.colors_array is not None else [7] * 54)
    reliable = best_sc >= threshold
    if best_st is None:
        blank = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.putText(blank, "No candidates", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return blank, None, None, best_sc, threshold, False
    colors = best_st.get_all_facelets()
    colors = align_observed_to_standard(colors)
    action_str = best_act if best_act else "None"
    rel = "" if reliable else " [UNRELIABLE]"
    title = f"Best: {action_str} (sc={best_sc:.1f} th={threshold:.1f}){rel}"
    return draw_unfolded_net(colors, title=title), best_act, best_st, best_sc, threshold, reliable


def build_diagnostic(obs, K, current_state, panel_h=540):
    p1 = draw_panel_orig(obs)
    p2 = draw_panel_annotated(obs, K)
    p3 = draw_panel_observed(obs)
    p4, best_act, best_st, best_sc, threshold, reliable = draw_panel_candidate(obs, current_state)

    def resize_to_h(img, h):
        ih, iw = img.shape[:2]
        return cv2.resize(img, (int(iw * h / ih), h))

    p1 = resize_to_h(p1, panel_h)
    p2 = resize_to_h(p2, panel_h)
    p3 = resize_to_h(p3, panel_h)
    p4 = resize_to_h(p4, panel_h)
    return np.hstack([p1, p2, p3, p4]), best_act, best_st, best_sc, threshold, reliable


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {OUT_DIR}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"无法打开视频: {VIDEO_PATH}")
        sys.exit(1)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    TOTAL_FRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频: {W}x{H}, {TOTAL_FRAMES} 帧")

    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    print("加载模型...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(
        K=K,
        color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )
    print("模型加载完成 (含 RedOrangeClassifier)")

    current_state = CubeStateEngine.solved()
    for move in parse_scramble(SCRAMBLE):
        current_state.apply_move(move)
    print(f"打乱: {SCRAMBLE}")

    _prev_rvec = None
    _prev_tvec = None
    success_count = 0
    fail_count = 0
    move_history = []
    frame_log = []

    FRAME_STEP = 5
    print(f"\n处理帧 0-{TOTAL_FRAMES - 1} (每{FRAME_STEP}帧)...")
    t_start = time.time()

    for frame_idx in range(0, TOTAL_FRAMES, FRAME_STEP):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, img_bgr = cap.read()
        if not ret:
            print(f"  无法读取 frame {frame_idx}, 停止")
            break
        frame_id = frame_idx

        obs, cur_rvec, cur_tvec = process_frame(
            frame_id, img_bgr, detector, segmenter, synthesizer, K,
            mahal_params_path=str(COLOR_STATS),
            rvec0=_prev_rvec, tvec0=_prev_tvec)

        if cur_rvec is not None:
            _prev_rvec = cur_rvec
            _prev_tvec = cur_tvec
            success_count += 1
        else:
            _prev_rvec = None
            _prev_tvec = None
            fail_count += 1

        diag, best_act, best_st, best_sc, threshold, reliable = build_diagnostic(obs, K, current_state)

        if best_st is not None and reliable:
            current_state = best_st
            if best_act is not None and (not move_history or best_act != move_history[-1]):
                move_history.append(best_act)

        out_path = OUT_DIR / f"diag_f{frame_id:04d}.jpg"
        cv2.imwrite(str(out_path), diag, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        anchor = anchor_summary(obs, synthesizer) if cur_rvec is not None else ""
        act_str = best_act if best_act else "None"
        rel_str = "" if reliable else " [U]"
        sc_str = f" sc={best_sc:.1f} th={threshold:.1f}{rel_str}"

        log_entry = {
            "frame": frame_id, "action": act_str, "score": round(best_sc, 1),
            "threshold": round(threshold, 1), "reliable": reliable,
        }
        frame_log.append(log_entry)

        print(f"  f{frame_id:04d} | {act_str:6s}{sc_str} | {anchor}")

        if frame_idx % 50 == 0:
            elapsed = time.time() - t_start
            processed = (frame_idx // FRAME_STEP) + 1
            total_to_process = (TOTAL_FRAMES + FRAME_STEP - 1) // FRAME_STEP
            fps_avg = processed / elapsed if elapsed > 0 else 0
            eta = (total_to_process - processed) / fps_avg if fps_avg > 0 else 0
            print(f"  [frame {frame_idx}] ok={success_count} fail={fail_count} | {fps_avg:.2f} fps | ETA {eta:.0f}s")

    cap.release()
    elapsed_total = time.time() - t_start

    # ── 保存元数据 ──
    meta = {
        "video": VIDEO_PATH,
        "scramble": SCRAMBLE,
        "frame_step": FRAME_STEP,
        "total_frames_processed": success_count + fail_count,
        "success": success_count,
        "fail": fail_count,
        "elapsed_s": round(elapsed_total, 1),
        "move_history": move_history,
        "per_frame": frame_log,
    }
    with open(OUT_DIR / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # ── 总结 ──
    print(f"\n{'='*60}")
    print(f"完成: {success_count} 帧成功, {fail_count} 失败 "
          f"(共 {success_count + fail_count} 帧, step={FRAME_STEP})")
    print(f"耗时: {elapsed_total:.1f}s")
    print(f"\n检测到的转动序列 ({len(move_history)} 步):")
    print(f"  {' '.join(move_history) if move_history else '(空)'}")
    print(f"\n输出: {OUT_DIR}/")
    print(f"  - diag_f*.jpg ({success_count + fail_count} 张诊断图)")
    print(f"  - metadata.json")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
