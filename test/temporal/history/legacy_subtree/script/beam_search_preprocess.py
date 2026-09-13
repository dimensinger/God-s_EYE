"""束搜索预处理: 对 finaltest.MOV 按间隔采样, 运行 A→B→C→D, 保存有效帧.

采样规则:
  - 每隔 10 帧取一帧
  - 如果某帧不可靠 → 逐帧后移, 直到找到可靠帧或间隔超过 50 帧
  - 不可靠判定: (centers<2 且 corners<4) 或 有色中心≤1

用法:
    python Vedio_beam_search/script/beam_search_preprocess.py
"""

import sys
import pickle
import logging
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from core.types import FrameObservation
from core.utils import (
    refine_cube_mask, camera_matrix,
    facelet_positions_with_morphology, facelet_uv_axes_with_morphology,
    project_facelet_polygon, visible_faces, FACELET_TO_FACE,
    FACE_NORMALS, model_edges_3d,
)
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from beam_core.visualizer import draw_unfolded_net
from beam_core.beam_search import align_observed_to_standard, swap_d_rows

VIDEO = str(_ROOT.parent / "finaltest.MOV")
KP_MODEL = _ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _ROOT / "test" / "color_analysis" / "mahal_params.json"
OUT_DIR = _ROOT / "Vedio_beam_search" / "output" / "test3"
LOG_DIR = _ROOT / "Vedio_beam_search" / "log"
LOG_FILE = LOG_DIR / "preprocess.log"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)

SAMPLE_INTERVAL = 10
MAX_GAP = 50
CENTER_FACELET_IDX = [4, 13, 22, 31, 40, 49]
UNKNOWN = 7

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
    handlers=[
        logging.FileHandler(str(LOG_FILE), encoding='utf-8'),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger('preprocess')

# BGR 配色: U/D/F/B/R/O → White/Yellow/Green/Blue/Red/Orange
COLOR_BGR = {
    0: (255, 255, 255),
    1: (0, 255, 255),
    2: (0, 255, 0),
    3: (255, 0, 0),
    4: (0, 0, 255),
    5: (0, 165, 255),
    7: (128, 128, 128),
}


def _process_frame_full(detector, segmenter, synthesizer,
                        frame_id: int, img_bgr: np.ndarray,
                        executor=None):
    """对单帧运行完整 A→B→C→D 管线, 返回 FrameObservation 或 None."""
    H, W = img_bgr.shape[:2]
    obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr,
                           image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

    # Module A + B: detector 和 segmenter 并行 (互不依赖)
    if executor is not None:
        fut_a = executor.submit(detector.process, obs)
        fut_b = executor.submit(segmenter.process, obs)
        fut_a.result()
        fut_b.result()
    else:
        detector.process(obs)
        segmenter.process(obs)

    if obs.cube_bbox is None:
        return None
    xb, yb, wb, hb = obs.cube_bbox
    if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
        return None

    if obs.cube_mask is None:
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[yb:yb + hb, xb:xb + wb] = 255
        obs.cube_mask = mask

    obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox,
                                     corners_2d=obs.corners_2d)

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
        hsegs = np.empty((0, 4), dtype=np.float64)
        hbuck = np.array([], dtype=np.int32)
    else:
        hsegs = lines.reshape(-1, 4).astype(np.float64)
        hbuck = np.array([line_angle_bucket(s) for s in hsegs], dtype=np.int32)

    # Module C: Pose
    sol = solve_pose_color_aware(
        obs.centers_2d, obs.corners_2d,
        hsegs if len(hsegs) > 0 else None,
        hbuck if len(hbuck) > 0 else None,
        obs.cube_bbox, obs.image_bgr, K,
        mahal_params_path=str(COLOR_STATS),
        w_center=1.0, w_corner=1.0, max_nfev=80,
    )
    if sol['rvec'] is None:
        return None

    obs.rvec = sol['rvec']
    obs.tvec = sol['tvec']
    obs.axis = sol.get('axis', 'z')
    obs.theta1_deg = sol['theta1_deg']
    obs.theta2_deg = sol['theta2_deg']

    # Module D: Color extraction
    synthesizer.process(obs)
    if obs.colors_array is None:
        return None

    return obs


def _is_reliable(obs: FrameObservation) -> bool:
    """检查帧是否可靠.

    False 条件 (任一满足):
      1. 可见中心 < 2 且 可见角点 < 4
      2. 6 个中心面元中 ≤1 个有确定颜色
    """
    centers_n = len(obs.centers_2d) if obs.centers_2d is not None else 0
    corners_n = len(obs.corners_2d) if obs.corners_2d is not None else 0
    if centers_n < 2 and corners_n < 4:
        return False

    colored_centers = sum(1 for i in CENTER_FACELET_IDX
                          if obs.colors_array[i] != UNKNOWN)
    if colored_centers <= 1:
        return False

    return True


def _draw_debug(obs: FrameObservation) -> np.ndarray:
    """绘制调试标注图: 3D 线框 + 面块颜色 + YOLO 关键点."""
    img = obs.image_bgr.copy()

    # ── 1. 3D 线框投影 ──
    if obs.rvec is not None and obs.axis is not None:
        try:
            edges_3d, normals_3d = model_edges_3d(obs.axis, obs.theta1_deg, obs.theta2_deg)
            R_mat, _ = cv2.Rodrigues(obs.rvec)
            n_cam = normals_3d @ R_mat.T
            vis_mask = n_cam[:, 2] < -1e-3
            vis_idx = np.where(vis_mask)[0]
            if len(vis_idx) > 0:
                pts_3d = edges_3d[vis_idx].reshape(-1, 3)
                pts_2d, _ = cv2.projectPoints(pts_3d, obs.rvec, obs.tvec, K, None)
                edges_2d = pts_2d.reshape(-1, 2, 2)
                for (p1, p2) in edges_2d.astype(int):
                    cv2.line(img, tuple(p1), tuple(p2), (0, 255, 0), 2, cv2.LINE_AA)
        except Exception:
            pass

    # ── 2. 面块颜色叠加 ──
    if obs.rvec is not None and obs.colors_array is not None and obs.axis is not None:
        try:
            positions = facelet_positions_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
            uv = facelet_uv_axes_with_morphology(obs.axis, obs.theta1_deg, obs.theta2_deg)
            R_mat2, _ = cv2.Rodrigues(obs.rvec)
            vis_faces_set = visible_faces(obs.rvec)
            overlay = img.copy()
            for i in range(54):
                face = FACELET_TO_FACE[i]
                if face not in vis_faces_set:
                    continue
                n_cam2 = R_mat2 @ FACE_NORMALS[face]
                if n_cam2[2] >= -1e-3:
                    continue
                poly = project_facelet_polygon(positions[i], uv[i, 0], uv[i, 1],
                                               obs.rvec, obs.tvec, K)
                if poly is None:
                    continue
                cid = obs.colors_array[i]
                bgr = COLOR_BGR.get(cid, (128, 128, 128))
                cv2.fillPoly(overlay, [np.int32(poly)], bgr)
            cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
        except Exception:
            pass

    # ── 3. 中心关键点 (大圆 + 颜色填充 + 边框) ──
    CENTER_NAMES = ['U', 'R', 'F', 'D', 'L', 'B']
    if obs.centers_2d is not None and obs.colors_array is not None:
        for i, idx in enumerate(CENTER_FACELET_IDX):
            if i < len(obs.centers_2d):
                pt = tuple(obs.centers_2d[i].astype(int))
                cid = obs.colors_array[idx]
                color = COLOR_BGR.get(cid, (128, 128, 128))
                # 外圈黑边
                cv2.circle(img, pt, 18, (0, 0, 0), 3)
                # 填充色
                cv2.circle(img, pt, 15, color, -1)
                # 面标签
                label = f"{CENTER_NAMES[i]}"
                cv2.putText(img, label, (pt[0] - 10, pt[1] + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3)
                cv2.putText(img, label, (pt[0] - 10, pt[1] + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    # ── 4. 角点关键点 (大菱形) ──
    if obs.corners_2d is not None:
        for i, pt in enumerate(obs.corners_2d):
            p = tuple(pt.astype(int))
            cv2.drawMarker(img, p, (0, 255, 255), cv2.MARKER_DIAMOND, 14, 3)
            cv2.drawMarker(img, p, (0, 180, 180), cv2.MARKER_DIAMOND, 10, 2)

    # ── 5. 信息栏 ──
    visible_n = sum(1 for c in obs.colors_array if c != UNKNOWN) if obs.colors_array is not None else 0
    centers_n = len(obs.centers_2d) if obs.centers_2d is not None else 0
    corners_n = len(obs.corners_2d) if obs.corners_2d is not None else 0
    lines = [
        f"F{obs.frame_id}",
        f"centers={centers_n}  corners={corners_n}  visible={visible_n}/54",
    ]
    if obs.theta1_deg is not None:
        lines.append(f"theta=({obs.theta1_deg:+.1f}, {obs.theta2_deg:+.1f}) axis={obs.axis}")

    y0 = 40
    for j, txt in enumerate(lines):
        y = y0 + j * 36
        cv2.putText(img, txt, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(img, txt, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # ── 六面展开图 (WCA 标准坐标系) ──
    if obs.colors_array is not None:
        aligned = swap_d_rows(align_observed_to_standard(obs.colors_array))
        net = draw_unfolded_net(list(aligned), title=f"f{obs.frame_id}  Observed (aligned)")

        # 右侧并排: debug 图缩小到高度 900, 展开图等比缩放
        H, W = img.shape[:2]
        target_h = 900
        scale = target_h / H
        debug_small = cv2.resize(img, (int(W * scale), target_h))
        net_h = target_h
        net_scale = net_h / net.shape[0]
        net_small = cv2.resize(net, (int(net.shape[1] * net_scale), net_h))

        gap_col = np.full((target_h, 8, 3), 30, dtype=np.uint8)
        img = np.hstack([debug_small, gap_col, net_small])

    return img


def main():
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 初始化模型
    logger.info("加载模型...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(K)
    executor = ThreadPoolExecutor(max_workers=2)
    logger.info("模型加载完成 (detector+segmenter 并行)")

    cap = cv2.VideoCapture(VIDEO)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"视频: {VIDEO}")
    logger.info(f"总帧数: {total_frames}, 间隔: {SAMPLE_INTERVAL}, 最大跳跃: {MAX_GAP}")
    logger.info(f"输出: {OUT_DIR}")
    logger.info(f"日志: {LOG_FILE}")

    # 恢复已保存的帧 (断点续跑, 按数值排序)
    saved = []
    if OUT_DIR.exists():
        existing = []
        for p in OUT_DIR.glob("f*_data.pkl"):
            try:
                fid = int(p.stem.split('_')[0][1:])
                existing.append(fid)
            except ValueError:
                pass
        saved = sorted(existing)
    if saved:
        logger.info(f"检测到 {len(saved)} 个已保存帧, 从 f{saved[-1] + SAMPLE_INTERVAL} 继续")

    next_sample = (saved[-1] + SAMPLE_INTERVAL) if saved else 0
    n_pose_fail = 0
    n_unreliable = 0
    n_forced = 0

    while next_sample < total_frames:
        frame_id = next_sample
        logger.info(f"[采样点 f{next_sample}] 开始处理 (已保存 {len(saved)} 帧)")

        found = False
        for offset in range(MAX_GAP + 1):
            fid = frame_id + offset
            if fid >= total_frames:
                break

            t0 = time.perf_counter()
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ret, img_bgr = cap.read()
            if not ret or img_bgr is None:
                logger.debug(f"  f{fid:>4d} → 读取失败")
                continue

            try:
                obs = _process_frame_full(detector, segmenter, synthesizer, fid, img_bgr, executor)
            except Exception:
                logger.debug(f"  f{fid:>4d} → 管线异常", exc_info=True)
                obs = None
            elapsed = time.perf_counter() - t0

            if obs is None:
                n_pose_fail += 1
                logger.debug(f"  f{fid:>4d} → pose/color失败 ({elapsed:.1f}s)")
            elif not _is_reliable(obs):
                n_unreliable += 1
                centers_n = len(obs.centers_2d) if obs.centers_2d is not None else 0
                corners_n = len(obs.corners_2d) if obs.corners_2d is not None else 0
                cc = sum(1 for i in CENTER_FACELET_IDX if obs.colors_array[i] != UNKNOWN)
                visible = sum(1 for c in obs.colors_array if c != UNKNOWN)
                logger.debug(f"  f{fid:>4d} → 不可靠 c={centers_n} k={corners_n} "
                             f"cc={cc} vis={visible} ({elapsed:.1f}s)")
            else:
                found = True
                visible = sum(1 for c in obs.colors_array if c != UNKNOWN)
                logger.info(f"  f{fid:>4d} → ✓ 可靠 c={len(obs.centers_2d)} "
                            f"k={len(obs.corners_2d)} vis={visible} "
                            f"skip={offset} ({elapsed:.1f}s)")
                break

        if not found:
            n_forced += 1
            fid = min(frame_id + MAX_GAP, total_frames - 1)
            logger.warning(f"  间隔超过 {MAX_GAP}, 强制使用 f{fid}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ret, img_bgr = cap.read()
            if ret and img_bgr is not None:
                try:
                    obs = _process_frame_full(detector, segmenter, synthesizer, fid, img_bgr, executor)
                except Exception:
                    logger.debug(f"  f{fid:>4d} → 强制帧管线异常", exc_info=True)
                    obs = None
            else:
                obs = None

            if obs is None:
                logger.error(f"  f{fid:>4d} → 强制帧也失败, 跳过")
                next_sample += SAMPLE_INTERVAL
                continue

        # 保存
        data = {
            'frame_id': obs.frame_id,
            'colors_array': list(obs.colors_array),
            'rvec': obs.rvec.copy() if obs.rvec is not None else None,
            'tvec': obs.tvec.copy() if obs.tvec is not None else None,
            'centers_2d': obs.centers_2d.copy() if obs.centers_2d is not None else None,
            'corners_2d': obs.corners_2d.copy() if obs.corners_2d is not None else None,
            'axis': obs.axis,
            'theta1_deg': obs.theta1_deg,
            'theta2_deg': obs.theta2_deg,
        }
        out_path = OUT_DIR / f"f{obs.frame_id}_data.pkl"
        with open(out_path, 'wb') as f:
            pickle.dump(data, f)

        debug_img = _draw_debug(obs)
        debug_path = OUT_DIR / f"f{obs.frame_id}_debug.jpg"
        cv2.imwrite(str(debug_path), debug_img, [cv2.IMWRITE_JPEG_QUALITY, 85])

        saved.append(obs.frame_id)
        logger.info(f"  → 保存 f{obs.frame_id}_data.pkl + debug.jpg "
                    f"[{len(saved)}/{next_sample // SAMPLE_INTERVAL + 1}]")

        next_sample = obs.frame_id + SAMPLE_INTERVAL

    cap.release()
    executor.shutdown(wait=True)

    # 写 frame_index.txt
    saved_sorted = sorted(saved)
    index_path = OUT_DIR / 'frame_index.txt'
    with open(index_path, 'w') as f:
        f.write(','.join(str(x) for x in saved_sorted))

    total_elapsed = time.perf_counter() - t_start
    logger.info(f"── 完成 ──")
    logger.info(f"保存帧数: {len(saved_sorted)}")
    logger.info(f"失败统计: pose/color={n_pose_fail} 不可靠={n_unreliable} 强制={n_forced}")
    logger.info(f"总耗时: {total_elapsed:.1f}s ({total_elapsed/len(saved_sorted):.1f}s/帧)" if saved_sorted else f"总耗时: {total_elapsed:.1f}s")
    logger.info(f"帧列表: {saved_sorted}")
    logger.info(f"索引文件: {index_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("预处理异常终止")
        raise
