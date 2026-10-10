# 历史诊断：旧检测器/旧姿态流程，仅用于复现实验。当前主管线统一使用run.py。
"""单帧姿态解算诊断: 左(视频+关键点+线框) + 右(展开图 RAW/ALIGNED).

用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/rubiks-cube-perception
    python test/test_single_frame.py 150
    python test/test_single_frame.py 150 --out test/single_frame_f150.jpg
"""

import sys
from pathlib import Path
import argparse

import cv2
import numpy as np

np.random.seed(42)
try:
    import torch
    torch.manual_seed(42)
except ImportError:
    pass

_REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(_REPO))

from core.pipeline.observation import FrameObservation
from core.shared import refine_cube_mask, camera_matrix
from core.shared.cube_model import model_edges_3d, visible_faces
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer
from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware
from core.temporal.beam_core.visualizer import draw_unfolded_net
from core.temporal.beam_core.beam_search import align_observed_to_standard, swap_d_rows

# ── 配置 ──────────────────────────────────────────────────
VIDEO_PATH = str(_REPO.parent / "GodsEYE_manual" / "test_Vedio" / "单手.MOV")
OUT_PATH = str(Path(__file__).resolve().parent / "single_frame.jpg")

KP_MODEL = _REPO / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _REPO / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _REPO / "test" / "module_d_state" / "development" / "color_analysis" / "mahal_params.json"

KP_RADIUS = 6           # 中心关键点圆圈半径
CORNER_SIZE = 14        # 角点十字半边长
LINE_THICKNESS = 3      # 线框线宽 (直接画在输出分辨率上)
NET_W = 700             # 右面板(展开图)宽度
TARGET_H = 900          # 最终输出高度


def process_single_frame(frame_id: int, cap: cv2.VideoCapture,
                         detector, segmenter, synthesizer, K,
                         mahal_params_path: str = "",
                         rvec0=None, tvec0=None):
    """读取指定帧并执行 A→B→C→D."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, img_bgr = cap.read()
    if not ret:
        raise RuntimeError(f"无法读取帧 {frame_id}")

    H, W = img_bgr.shape[:2]
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr, image_gray=img_gray)

    # A: Detector
    detector.process(obs)
    if obs.cube_bbox is None:
        return obs, False, None, None
    xb, yb, wb, hb = obs.cube_bbox
    if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
        return obs, False, None, None

    # B: Segmenter
    segmenter.process(obs)
    if obs.cube_mask is None:
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask

    obs.cube_mask = refine_cube_mask(
        obs.image_bgr, obs.cube_mask, obs.cube_bbox,
        corners_2d=obs.corners_2d,
    )

    # C: Pose
    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d,
        None, None,                    # Hough 不可靠, 不用
        obs.cube_bbox,
        obs.image_bgr, K,
        mahal_params_path=mahal_params_path,
        w_center=2.0, w_corner=1.0,    # 中心:角点 = 2:1
        max_nfev=80,
        parallel_axes=True,
        verbose=True,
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

    # D: Color
    synthesizer.process(obs)
    return obs, True, sol['rvec'].copy(), sol['tvec'].copy()


def draw_annotated(obs: FrameObservation, K: np.ndarray) -> np.ndarray:
    """左面板: 视频帧 + 关键点 + 线框 (无颜色圆点).

    先等比缩放原图, 再在缩后图画标注, 保证线宽不随缩放变化.
    """
    img = obs.image_bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    orig_W, orig_H = img.shape[1], img.shape[0]

    # 等比缩放到目标高度
    scale = TARGET_H / orig_H
    new_w = int(orig_W * scale)
    img = cv2.resize(img, (new_w, TARGET_H))

    def sp(pt):
        """原始坐标 → 缩放后坐标."""
        return int(pt[0] * scale), int(pt[1] * scale)

    # 中心关键点 (小圆点)
    if obs.centers_2d is not None:
        for pt in obs.centers_2d:
            px, py = sp(pt)
            r = max(5, KP_RADIUS)
            cv2.circle(img, (px, py), r + 2, (0, 0, 0), 3)
            cv2.circle(img, (px, py), r, (0, 255, 0), -1)

    # 角点 (大号十字)
    if obs.corners_2d is not None:
        for pt in obs.corners_2d:
            px, py = sp(pt)
            d = max(4, CORNER_SIZE)
            cv2.line(img, (px - d, py - d), (px + d, py + d), (0, 0, 0), 4)
            cv2.line(img, (px - d, py + d), (px + d, py - d), (0, 0, 0), 4)
            cv2.line(img, (px - d, py - d), (px + d, py + d), (255, 180, 50), 3)
            cv2.line(img, (px - d, py + d), (px + d, py - d), (255, 180, 50), 3)

    # 缩放 K 矩阵并投影线框
    K_scaled = K.copy()
    K_scaled[0, 0] *= scale
    K_scaled[1, 1] *= scale
    K_scaled[0, 2] *= scale
    K_scaled[1, 2] *= scale

    if obs.rvec is not None:
        ax = obs.axis or 'z'
        t1 = obs.theta1_deg or 0.0
        t2 = obs.theta2_deg or 0.0
        try:
            edges_3d, normals_3d = model_edges_3d(ax, t1, t2)
            R_mat, _ = cv2.Rodrigues(obs.rvec)
            n_cam = normals_3d @ R_mat.T
            vis_mask = n_cam[:, 2] < -1e-3
            vis_idx = np.where(vis_mask)[0]
            if len(vis_idx) > 0:
                pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                pts_2d, _ = cv2.projectPoints(pts_3d, obs.rvec, obs.tvec, K_scaled, None)
                for (p1, p2) in pts_2d.reshape(-1, 2, 2).astype(int):
                    cv2.line(img, tuple(p1), tuple(p2), (0, 0, 0),
                             LINE_THICKNESS, cv2.LINE_AA)
        except Exception:
            pass

    # HUD
    n_known = sum(1 for c in obs.colors_array if c != 7) if obs.colors_array is not None else 0
    vis_faces = visible_faces(obs.rvec) if obs.rvec is not None else set()
    hud = [
        f"Frame {obs.frame_id}",
        f"Theta ({obs.theta1_deg:+.1f}, {obs.theta2_deg:+.1f})  axis={obs.axis}",
        f"Known {n_known}/54  faces {sorted(vis_faces)}",
    ]
    for j, txt in enumerate(hud):
        y = 55 + j * 48
        cv2.putText(img, txt, (20, y), font, 0.8, (0, 0, 0), 5)
        cv2.putText(img, txt, (20, y), font, 0.8, (220, 220, 220), 2)

    return img


def draw_nets(obs: FrameObservation) -> np.ndarray:
    """右面板: RAW + ALIGNED 两个展开图, 居中排列."""
    panel = np.full((TARGET_H, NET_W, 3), 40, dtype=np.uint8)
    colors_list = list(obs.colors_array) if obs.colors_array is not None else [7] * 54

    raw_net = draw_unfolded_net(colors_list, title=f"f{obs.frame_id} RAW (body-frame)")
    try:
        aligned = swap_d_rows(align_observed_to_standard(colors_list))
    except Exception:
        aligned = colors_list
    aligned_net = draw_unfolded_net(aligned, title="ALIGNED (standard)")

    # 将两个展开图缩放到适合面板高度
    target_w = NET_W - 40
    gap = 20
    available_h = TARGET_H - gap
    nets = []
    ratios = []
    for net in [raw_net, aligned_net]:
        nh, nw = net.shape[:2]
        ratios.append(nh / nw)
    total_ratio = sum(ratios)
    h1 = int(available_h * ratios[0] / total_ratio)
    h2 = int(available_h * ratios[1] / total_ratio)
    nets.append(cv2.resize(raw_net, (target_w, h1), interpolation=cv2.INTER_LANCZOS4))
    nets.append(cv2.resize(aligned_net, (target_w, h2), interpolation=cv2.INTER_LANCZOS4))

    total_h = h1 + gap + h2
    y0 = max(0, (TARGET_H - total_h) // 2)
    panel[y0:y0 + h1, 20:20 + target_w] = nets[0]
    y1 = y0 + h1 + gap
    panel[y1:y1 + h2, 20:20 + target_w] = nets[1]

    return panel


def main():
    parser = argparse.ArgumentParser(description="单帧姿态解算诊断")
    parser.add_argument("frame_id", type=int, help="帧号")
    parser.add_argument("--video", type=str, default=VIDEO_PATH, help="视频路径")
    parser.add_argument("--out", type=str, default=OUT_PATH, help="输出图片路径")
    parser.add_argument("--device", type=str, default="mps", help="推理设备")
    parser.add_argument("--warm-start", type=str, default=None,
                        help="从指定 PKL 文件加载 rvec/tvec 作为初值 (模拟管线热启动)")
    args = parser.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # 热启动: 加载前帧位姿作为初值
    rvec0, tvec0 = None, None
    if args.warm_start:
        import pickle
        with open(args.warm_start, 'rb') as f:
            ws = pickle.load(f)
        rvec0 = ws.get('rvec')
        tvec0 = ws.get('tvec')
        print(f"热启动: 从 {args.warm_start} 加载 rvec/tvec")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"无法打开视频: {args.video}")
        sys.exit(1)

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"视频: {W}x{H}")

    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

    print("加载模型...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device=args.device)
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device=args.device)
    synthesizer = BitboardSynthesizer(
        K=K,
        color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )
    print("OK")

    print(f"\n处理 f{args.frame_id}...")
    obs, success, rvec, tvec = process_single_frame(
        args.frame_id, cap, detector, segmenter, synthesizer, K,
        mahal_params_path=str(COLOR_STATS),
        rvec0=rvec0, tvec0=tvec0,
    )

    cap.release()

    if not success:
        print(f"帧 {args.frame_id} 解算失败!")
        sys.exit(1)

    print(f"  axis={obs.axis} theta=({obs.theta1_deg:.1f}, {obs.theta2_deg:.1f})")
    nc = sum(1 for c in obs.colors_array if c != 7) if obs.colors_array is not None else 0
    print(f"  known facelets={nc}/54")

    # 绘制
    left = draw_annotated(obs, K)
    right = draw_nets(obs)
    canvas = np.hstack([left, right])

    cv2.imwrite(str(args.out), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"输出: {args.out}")


if __name__ == "__main__":
    main()
