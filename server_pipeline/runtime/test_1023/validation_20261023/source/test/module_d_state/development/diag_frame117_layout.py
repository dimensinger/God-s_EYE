"""Frame 117 诊断: 锚点推算验证 — 原图 + 关键点标注 + 展开图.

用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/rubiks-cube-perception
    python test/diag_frame117_layout.py
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

np.random.seed(42)

PERCEPTION_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = PERCEPTION_ROOT
sys.path.insert(0, str(PERCEPTION_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from core.shared import refine_cube_mask, camera_matrix
from core.shared.cube_model import model_edges_3d, FACELET_TO_FACE, FACE_NORMALS, CENTERS_3D
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_d_state.bitboard_synthesizer import (
    BitboardSynthesizer,
    deduce_layout_from_anchors,
    _CENTER_IDX_TO_FACE,
    LAB_WEIGHTS,
    _NON_ANCHOR_COLORS,
    _mahal_distance,
)
from core.module_c_pose.geometry_pnp import line_angle_bucket
from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware
from core.temporal.beam_core.visualizer import draw_unfolded_net

# ── 配置 ──────────────────────────────────────────────────────────────
FRAME_ID = 0
VIDEO_PATH = str(PROJECT_ROOT / "Vedio_visualization" / "IMG_1106.MOV")
OUT_PATH = str(PERCEPTION_ROOT / "test" / "diag_frame0_layout.jpg")

KP_MODEL = PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"

COLOR_NAMES_ZH = {0: "白", 1: "黄", 2: "绿", 3: "蓝", 4: "红", 5: "橙", 7: "?"}
COLOR_BGR = {
    0: (255, 255, 255), 1: (0, 255, 255), 2: (0, 255, 0),
    3: (255, 0, 0), 4: (0, 0, 255), 5: (0, 165, 255), 7: (128, 128, 128),
}
FACE_IDX_NAMES = {0: "U", 1: "R", 2: "F", 3: "D", 4: "L", 5: "B"}

PANEL_W = 640


# ── 管线 ──────────────────────────────────────────────────────────────
def process_frame(frame_id, img_bgr, detector, segmenter, synthesizer, K,
                  mahal_params_path="", rvec0=None, tvec0=None):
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
        max_nfev=80,
        rvec0=rvec0, tvec0=tvec0,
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


# ── 诊断输出 ───────────────────────────────────────────────────────────
def print_anchor_diagnosis(obs, synthesizer):
    """打印锚点推算的关键信息."""
    print("\n" + "=" * 60)
    print(f"Frame {FRAME_ID} — 锚点推算诊断")
    print("=" * 60)

    if not hasattr(synthesizer, 'last_facelets_lab') or synthesizer.last_facelets_lab is None:
        print("[!] synthesizer 没有 last_facelets_lab, 无法诊断")
        return

    lab = synthesizer.last_facelets_lab
    vis = synthesizer.last_vis_mask
    if vis is None:
        print("[!] 无可见面信息")
        return

    learned_centers_raw = synthesizer.last_learned_centers
    cluster_to_color = synthesizer.last_cluster_to_color
    mahal_stats = synthesizer.mahal_stats

    print("\n── 可见中心面颜色 (聚类结果) ──")
    anchors = {}
    for idx, face in _CENTER_IDX_TO_FACE.items():
        face_name = FACE_IDX_NAMES.get(face, "?")
        status = "✓" if vis[idx] else "✗ 不可见"
        if vis[idx]:
            diff = (lab[idx] - learned_centers_raw) * LAB_WEIGHTS
            cluster = int(np.argmin(np.sum(diff ** 2, axis=1)))
            color_id = int(cluster_to_color[cluster])
            is_anchor = color_id not in _NON_ANCHOR_COLORS

            # Mahalanobis check
            maha_ok = True
            maha_dist = None
            if mahal_stats is not None and color_id in mahal_stats:
                st = mahal_stats[color_id]
                maha_dist = _mahal_distance(lab[idx], st["center"], st["inv_cov"])
                maha_ok = maha_dist <= st["radius_90"]

            tag = ""
            if is_anchor and maha_ok:
                anchors[face] = color_id
                tag = " ← 锚点"
            elif is_anchor and not maha_ok:
                tag = " (Mahal 超 r90, 不作为锚点)"
            elif not is_anchor:
                tag = f" (红/橙, 非锚点)"

            print(f"  face[{face}]={face_name}  →  "
                  f"color={color_id}({COLOR_NAMES_ZH[color_id]}), "
                  f"Lab=({lab[idx][0]:.0f},{lab[idx][1]:.0f},{lab[idx][2]:.0f})"
                  f"{tag}  {status}")
        else:
            print(f"  face[{face}]={face_name}  —  {status}")

    print(f"\n  锚点数量: {len(anchors)}/6")

    if len(anchors) >= 2:
        from core.module_d_state.bitboard_synthesizer import ALL_ROTATIONS
        consistent = []
        for layout, sigma in ALL_ROTATIONS:
            if all(layout[fi] == cid for fi, cid in anchors.items()):
                consistent.append((layout, sigma))
        print(f"  一致的旋转数: {len(consistent)}/24")
        if len(consistent) == 1:
            layout, sigma = consistent[0]
            print(f"  ✓ 锚点推算成功! 推断布局:")
            for fi in range(6):
                print(f"    {FACE_IDX_NAMES[fi]} → {COLOR_NAMES_ZH[layout[fi]]}"
                      f"({layout[fi]})")
        elif len(consistent) == 0:
            print(f"  ✗ 锚点矛盾! 没有旋转与所有锚点一致")
        else:
            print(f"  ~ 锚点不足 (如全在对向面), 回退到 cost-minimization")
    else:
        print(f"  锚点不足, 保持 cost-minimization 推断")

    # 最终结果
    print("\n── 最终 colors_array 中心块 ──")
    if obs.colors_array is not None:
        for idx, face in _CENTER_IDX_TO_FACE.items():
            face_name = FACE_IDX_NAMES.get(face, "?")
            c = obs.colors_array[idx]
            print(f"  face[{face}]={face_name} → {c}({COLOR_NAMES_ZH.get(c, '?')})")
    print("=" * 60 + "\n")


# ── 可视化 ─────────────────────────────────────────────────────────────
def draw_left_panel(obs, K, H):
    """左面板: 原图 + 标注."""
    img = obs.image_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    if obs.cube_bbox is not None:
        xb, yb, wb, hb = obs.cube_bbox
        cv2.rectangle(img, (xb, yb), (xb + wb, yb + hb), (0, 255, 0), 4)

        if obs.cube_mask is not None:
            overlay = np.zeros_like(img)
            overlay[obs.cube_mask > 0] = (80, 120, 255)
            img = cv2.addWeighted(img, 0.75, overlay, 0.25, 0)

        if obs.centers_2d is not None:
            for pt in obs.centers_2d.astype(int):
                cv2.circle(img, tuple(pt), 8, (0, 255, 0), 3)
        if obs.corners_2d is not None:
            for pt in obs.corners_2d.astype(int):
                cv2.circle(img, tuple(pt), 8, (0, 100, 255), 3)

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

    txt = f"Frame {obs.frame_id} | Theta({obs.theta1_deg:+.1f},{obs.theta2_deg:+.1f})"
    cv2.putText(img, txt, (20, 40), font, 0.9, (0, 0, 0), 4)
    cv2.putText(img, txt, (20, 40), font, 0.9, (220, 220, 220), 2)

    return img


def draw_mid_panel(obs, K, H):
    """中面板: 关键点标注 + 颜色标签 (cube bbox 裁剪)."""
    img = obs.image_bgr.copy()
    if obs.cube_bbox is not None:
        xb, yb, wb, hb = obs.cube_bbox
        margin = 40
        x0 = max(0, xb - margin)
        y0 = max(0, yb - margin)
        x1 = min(img.shape[1], xb + wb + margin)
        y1 = min(img.shape[0], yb + hb + margin)
        img = img[y0:y1, x0:x1]
        offset_x, offset_y = x0, y0
    else:
        offset_x, offset_y = 0, 0

    font = cv2.FONT_HERSHEY_SIMPLEX

    # 用姿态投影 6 个面的 3D 中心点到 2D (替代 YOLO centers_2d, 后者无序且可能缺失)
    # CENTERS_3D 顺序: [U, D, F, B, L, R]; 循环需按 [U, R, F, D, L, B] 迭代
    if obs.rvec is not None and obs.colors_array is not None:
        CENTER_IDXS = [4, 13, 22, 31, 40, 49]    # facelet idx → face [U, R, F, D, L, B]
        REORDER = [0, 5, 2, 1, 4, 3]              # CENTERS_3D[idx] for face [U, R, F, D, L, B]
        centers_ordered = CENTERS_3D[REORDER].astype(np.float32)
        pts_2d, _ = cv2.projectPoints(centers_ordered, obs.rvec, obs.tvec, K, None)
        for ci, idx in enumerate(CENTER_IDXS):
            pt = pts_2d[ci].ravel()
            px = int(pt[0] - offset_x)
            py = int(pt[1] - offset_y)
            cid = obs.colors_array[idx] if idx < len(obs.colors_array) else 7
            color_bgr = COLOR_BGR.get(cid, (128, 128, 128))
            name = COLOR_NAMES_ZH.get(cid, "?")
            cv2.circle(img, (px, py), 16, (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2])), -1)
            cv2.circle(img, (px, py), 16, (0, 0, 0), 2)
            cv2.putText(img, name, (px + 18, py + 6), font, 0.6,
                        (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2])), 2)
            cv2.putText(img, name, (px + 18, py + 6), font, 0.6, (0, 0, 0), 1)

    # 标注角点
    if obs.corners_2d is not None:
        for pt in obs.corners_2d.astype(int):
            px = pt[0] - offset_x
            py = pt[1] - offset_y
            cv2.circle(img, (px, py), 6, (0, 100, 255), -1)

    cv2.putText(img, "Keypoints + Color", (10, 28), font, 0.8, (0, 0, 0), 3)
    cv2.putText(img, "Keypoints + Color", (10, 28), font, 0.8, (220, 220, 220), 1)

    return img


def draw_right_panel(obs, H):
    """右面板: 展开图."""
    colors = list(obs.colors_array) if obs.colors_array is not None else [7] * 54

    from core.temporal.beam_core.beam_search import align_observed_to_standard
    colors_std = align_observed_to_standard(colors)

    # D 面行序修正 (与 visualizer 保持一致)
    colors_std[27:30], colors_std[33:36] = colors_std[33:36], colors_std[27:30]

    net = draw_unfolded_net(colors_std, title=f"Unfolded (f{obs.frame_id})")
    net_h, net_w = net.shape[:2]
    scale = PANEL_W / net_w
    new_h = int(net_h * scale)
    net = cv2.resize(net, (PANEL_W, new_h), interpolation=cv2.INTER_LANCZOS4)

    panel = np.full((H, PANEL_W, 3), 45, dtype=np.uint8)
    y0 = (H - new_h) // 2
    panel[y0:y0 + new_h, :] = net
    return panel


# ── main ───────────────────────────────────────────────────────────────
def main():
    print(f"加载模型...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(
        K=camera_matrix(1080, 1920, focal_mm=13.0, sensor_h_mm=24.0),
        color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )
    print("模型加载完成")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"无法打开视频: {VIDEO_PATH}")
        sys.exit(1)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    # 跳到 frame 117
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_ID)
    ret, img_bgr = cap.read()
    cap.release()
    if not ret:
        print(f"无法读取 frame {FRAME_ID}")
        sys.exit(1)

    t0 = time.time()
    obs, success, _, _ = process_frame(
        FRAME_ID, img_bgr, detector, segmenter, synthesizer, K,
        mahal_params_path=str(COLOR_STATS))
    elapsed = time.time() - t0

    print(f"\n处理耗时: {elapsed:.2f}s, success={success}")

    if success:
        print_anchor_diagnosis(obs, synthesizer)

    # ── 拼接三栏图 ──
    target_h = 800
    scale = target_h / H
    left = cv2.resize(draw_left_panel(obs, K, H), (int(W * scale), target_h))
    mid = cv2.resize(draw_mid_panel(obs, K, H), (int(W * scale), target_h))
    right = draw_right_panel(obs, target_h)

    frame_out = np.hstack([left, mid, right])
    cv2.imwrite(OUT_PATH, frame_out)
    print(f"输出: {OUT_PATH}")


if __name__ == "__main__":
    main()
