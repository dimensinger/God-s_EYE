"""逐帧诊断第 58/59 帧: 对比中间结果, 排查 loss 突增原因.

用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/Vedio_beam_search
    python script/diag_frame59.py
"""

import sys
import json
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

from beam_core.visualizer import draw_unfolded_net, FACE_NAMES, FACE_RANGES
from beam_core.beam_search import align_observed_to_standard
from core.types import FrameObservation
from core.utils import refine_cube_mask, camera_matrix
from core.utils.cube_model import model_edges_3d, CENTERS_3D
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.geometry_pnp_color import (
    solve_pose_color_aware, identify_centers_by_color,
    coarse_pose_from_colored_centers, refine_pose_per_axis,
)

# ---------------------------------------------------------------------------
VIDEO_PATH = str(PROJECT_ROOT / "Vedio_visualization" / "IMG_1106.MOV")
OUT_DIR = PROJECT_ROOT / "output" / "diag_frame59"
KP_MODEL = PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"

WCA_NAMES = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'R', 5: 'O', 7: '?'}


def read_frame(cap, frame_id):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, img = cap.read()
    if not ret:
        raise RuntimeError(f"Cannot read frame {frame_id}")
    return img


def annotate_keypoints(img, centers_2d, corners_2d, centers_dict):
    """标注 keypoints, 用颜色标记已识别中心."""
    out = img.copy()
    # corners — 橙点
    if corners_2d is not None:
        for pt in corners_2d.astype(int):
            cv2.circle(out, tuple(pt), 10, (255, 140, 0), 3)
            cv2.circle(out, tuple(pt), 4, (255, 140, 0), -1)
    # centers — 用 WCA 颜色标记
    face_bgr = {0: (220, 220, 220), 1: (0, 220, 220), 2: (0, 220, 0),
                3: (220, 0, 0), 4: (0, 0, 220), 5: (0, 140, 220)}
    if centers_2d is not None:
        for i, pt in enumerate(centers_2d.astype(int)):
            if centers_dict:
                # 找到这个点对应的 physical_id
                pid = None
                for pid_c, pc in centers_dict.items():
                    if abs(pc[0] - pt[0]) < 3 and abs(pc[1] - pt[1]) < 3:
                        pid = pid_c
                        break
                if pid is not None:
                    color = face_bgr.get(pid, (200, 200, 200))
                    cv2.circle(out, tuple(pt), 14, color, 4)
                    cv2.circle(out, tuple(pt), 5, color, -1)
                    cv2.putText(out, WCA_NAMES.get(pid, '?'), (pt[0] + 15, pt[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    continue
            cv2.circle(out, tuple(pt), 14, (0, 255, 0), 4)
            cv2.circle(out, tuple(pt), 5, (0, 255, 0), -1)
    return out


def draw_wireframe(img, rvec, tvec, K, axis, t1, t2, color=(0, 0, 0)):
    """投影 3D wireframe."""
    out = img.copy()
    if rvec is None:
        return out
    try:
        edges_3d, normals_3d = model_edges_3d(axis, t1, t2)
        R_mat, _ = cv2.Rodrigues(rvec)
        n_cam = normals_3d @ R_mat.T
        vis_mask = n_cam[:, 2] < -1e-3
        vis_idx = np.where(vis_mask)[0]
        if len(vis_idx) > 0:
            pts_3d = edges_3d[vis_idx].reshape(-1, 3)
            pts_2d, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, None)
            edges_2d = pts_2d.reshape(-1, 2, 2)
            for (p1, p2) in edges_2d.astype(int):
                cv2.line(out, tuple(p1), tuple(p2), color, 2, cv2.LINE_AA)
    except Exception:
        pass
    return out


def draw_centers_reproj(img, rvec, tvec, K, centers_dict):
    """绘制有色中心的投影点并与 YOLO 点连线."""
    out = img.copy()
    if rvec is None or not centers_dict:
        return out
    face_bgr = {0: (220, 220, 220), 1: (0, 220, 220), 2: (0, 220, 0),
                3: (220, 0, 0), 4: (0, 0, 220), 5: (0, 140, 220)}
    proj_all, _ = cv2.projectPoints(CENTERS_3D, rvec, tvec, K, None)
    proj_all = proj_all.reshape(-1, 2)
    for pid, pt_obs in centers_dict.items():
        pt_proj = proj_all[pid]
        cv2.circle(out, tuple(pt_proj.astype(int)), 8, face_bgr.get(pid, (200, 200, 200)), -1)
        cv2.circle(out, tuple(pt_obs.astype(int)), 8, (0, 255, 255), -1)
        cv2.line(out, tuple(pt_obs.astype(int)), tuple(pt_proj.astype(int)),
                 (0, 255, 255), 2)
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {OUT_DIR}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"无法打开视频: {VIDEO_PATH}")
        sys.exit(1)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    print("加载模型...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(
        K=K, color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )

    # 读取 58 & 59
    img58 = read_frame(cap, 58)
    img59 = read_frame(cap, 59)
    cap.release()

    panel_h = 720

    for label, img_bgr, fid in [("58", img58, 58), ("59", img59, 59)]:
        print(f"\n{'='*70}")
        print(f"  Frame {fid}")
        print(f"{'='*70}")

        H_img, W_img = img_bgr.shape[:2]
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        obs = FrameObservation(frame_id=fid, image_bgr=img_bgr, image_gray=img_gray)

        # ---- Module A ----
        detector.process(obs)
        print(f"\n[A] YOLO detect:")
        print(f"    cube_bbox = {obs.cube_bbox}")
        print(f"    centers_2d = {obs.centers_2d.shape if obs.centers_2d is not None else None}"
              f"  ({len(obs.centers_2d) if obs.centers_2d is not None else 0} pts)")
        print(f"    corners_2d = {obs.corners_2d.shape if obs.corners_2d is not None else None}"
              f"  ({len(obs.corners_2d) if obs.corners_2d is not None else 0} pts)")

        if obs.cube_bbox is None:
            print("  FAIL: no bbox")
            continue

        # ---- Module B ----
        segmenter.process(obs)
        if obs.cube_mask is None:
            xb, yb, wb, hb = obs.cube_bbox
            mask = np.zeros((H_img, W_img), dtype=np.uint8)
            mask[yb:yb + hb, xb:xb + wb] = 255
            obs.cube_mask = mask
        obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox,
                                          corners_2d=obs.corners_2d)

        # ---- Color-based center identification ----
        print(f"\n[B] Color center ID:")
        centers_dict = identify_centers_by_color(
            img_bgr, obs.centers_2d, str(COLOR_STATS))
        print(f"    centers_dict: {{{', '.join(f'{k}:{WCA_NAMES[k]}' for k in sorted(centers_dict.keys()))}}}")
        face_names = {0: 'U', 1: 'D', 2: 'F', 3: 'B', 4: 'L', 5: 'R'}
        for pid, pt in sorted(centers_dict.items()):
            print(f"      {face_names[pid]}  face (id={pid}) at ({pt[0]:.0f}, {pt[1]:.0f})")

        # ---- Coarse PnP ----
        print(f"\n[C] Coarse PnP:")
        pnp_result = coarse_pose_from_colored_centers(centers_dict, K, obs.cube_bbox)
        if pnp_result is None:
            print("    FAIL: PnP returned None")
            continue
        rvec_pnp, tvec_pnp = pnp_result
        print(f"    rvec_pnp = {rvec_pnp.flatten()}")
        print(f"    tvec_pnp = {tvec_pnp.flatten()}")

        # ---- Hough lines ----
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
            hsegs = np.empty((0, 4), dtype=np.float64)
            hbuck = np.array([], dtype=np.int32)
        else:
            hsegs = lines.reshape(-1, 4).astype(np.float64)
            hbuck = np.array([line_angle_bucket(s) for s in hsegs], dtype=np.int32)
        print(f"    Hough lines: {len(hsegs)}")

        # ---- Full solver ----
        print(f"\n[D] Full solve_pose_color_aware:")
        sol = solve_pose_color_aware(
            obs.centers_2d, obs.corners_2d,
            hsegs if len(hsegs) > 0 else None,
            hbuck if len(hbuck) > 0 else None,
            obs.cube_bbox, obs.image_bgr, K,
            mahal_params_path=str(COLOR_STATS),
            max_nfev=80,
        )
        print(f"    rvec     = {sol['rvec'].flatten() if sol['rvec'] is not None else 'None'}")
        print(f"    tvec     = {sol['tvec'].flatten() if sol['tvec'] is not None else 'None'}")
        print(f"    axis     = {sol['axis']}")
        print(f"    theta1   = {sol['theta1_deg']}")
        print(f"    theta2   = {sol['theta2_deg']}")
        print(f"    cost     = {sol['cost']:.1f}")
        print(f"    cost_c   = {sol['cost_center']:.1f}")
        print(f"    cost_v   = {sol['cost_corner']:.1f}")
        print(f"    cost_e   = {sol['cost_edge']:.1f}")
        print(f"    cost_b   = {sol['cost_bbox']:.1f}")

        # 三轴详情
        if sol.get('axis_results'):
            print(f"\n    Per-axis refine results:")
            for ax in ('x', 'y', 'z'):
                r = sol['axis_results'].get(ax)
                if r:
                    print(f"      {ax}: cost={r['cost']:.1f}  "
                          f"(c={r['cost_center']:.1f} v={r['cost_corner']:.1f} "
                          f"e={r['cost_edge']:.1f} b={r['cost_bbox']:.1f})  "
                          f"θ=({r['theta1_deg']:+.1f}, {r['theta2_deg']:+.1f})")
                else:
                    print(f"      {ax}: FAILED")

            # 看最优轴是否选对
            best_ax = sol['axis']
            for ax in ('x', 'y', 'z'):
                if ax != best_ax and ax in sol['axis_results']:
                    r = sol['axis_results'][ax]
                    if r['cost'] < sol['cost'] + 1.0:  # 相近的
                        print(f"      ⚠ {ax} 轴 cost 与最优 {best_ax} 接近!")

        # ---- Module D: Color extraction ----
        if sol['rvec'] is not None:
            obs.rvec = sol['rvec']
            obs.tvec = sol['tvec']
            obs.axis = sol['axis']
            obs.theta1_deg = sol['theta1_deg']
            obs.theta2_deg = sol['theta2_deg']
            synthesizer.process(obs)
            n_vis = sum(1 for c in obs.colors_array if c != 7) if obs.colors_array else 0
            print(f"\n[E] Color extraction: {n_vis}/54 facelets visible")
            for fname, frange in zip(FACE_NAMES, FACE_RANGES):
                row = [WCA_NAMES.get(obs.colors_array[i], '?') for i in frange]
                print(f"      {fname}: {row[0:3]} | {row[3:6]} | {row[6:9]}")

        # ---- 可视化 ----
        panels = []

        # Panel 1: 原图
        p1 = cv2.resize(img_bgr, (int(W_img * panel_h / H_img), panel_h))

        # Panel 2: keypoint 标注 (有色中心)
        p2 = annotate_keypoints(img_bgr, obs.centers_2d, obs.corners_2d, centers_dict)
        p2 = draw_wireframe(p2, sol['rvec'], sol['tvec'], K,
                            sol['axis'] or 'z',
                            sol['theta1_deg'] or 0.0,
                            sol['theta2_deg'] or 0.0)
        # HUD
        hud = [f"Frame {fid}", f"axis={sol['axis']}",
               f"theta=({sol['theta1_deg']:+.1f}, {sol['theta2_deg']:+.1f})",
               f"cost={sol['cost']:.0f}"]
        for j, txt in enumerate(hud):
            y = 40 + j * 35
            cv2.putText(p2, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(p2, txt, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        p2 = cv2.resize(p2, (int(W_img * panel_h / H_img), panel_h))

        # Panel 3: 中心投影 vs 观测
        p3 = draw_centers_reproj(img_bgr, sol['rvec'], sol['tvec'], K, centers_dict)
        p3 = cv2.resize(p3, (int(W_img * panel_h / H_img), panel_h))

        # Panel 4: 观测颜色展开图
        if obs.colors_array is not None:
            colors = align_observed_to_standard(obs.colors_array)
            colors = list(colors)
            colors[27:30], colors[33:36] = colors[33:36], colors[27:30]
            p4 = draw_unfolded_net(colors, title=f"Observed (f{fid})")
            p4_h, p4_w = p4.shape[:2]
            scale = panel_h / p4_h
            p4 = cv2.resize(p4, (int(p4_w * scale), panel_h))
        else:
            p4 = np.full((panel_h, 400, 3), 50, dtype=np.uint8)

        diag = np.hstack([p1, p2, p3, p4])
        out_path = str(OUT_DIR / f"frame{fid}_diag.jpg")
        cv2.imwrite(out_path, diag, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        print(f"  已保存: {out_path}")

    # ---- 对比总结 ----
    print(f"\n{'='*70}")
    print(f"  对比总结")
    print(f"{'='*70}")
    print(f"\n  关键差异:")
    print(f"  - 视觉上 58/59 几乎一致 (同一时刻相邻帧)")
    print(f"  - 对比上面的 YOLO keypoint 数量、center 颜色识别结果、PnP 初值、")
    print(f"    三轴 LM 收敛结果，定位差异来源")
    print(f"\n  输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
