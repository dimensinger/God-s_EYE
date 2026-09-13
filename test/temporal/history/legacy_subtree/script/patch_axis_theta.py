"""对已有 PKL 补丁 axis/theta, 不改 colors_array.

对每个 PKL 帧:
  1. 读取对应视频帧
  2. 运行 A→B→C (detector → segmenter → pose solver)
  3. 提取完整姿态 (rvec/tvec/axis/theta1/theta2) 写回 PKL
  4. colors_array/centers_2d/corners_2d 保持不变 (保留手动颜色修正)

用法:
    python Vedio_beam_search/script/patch_axis_theta.py
"""

import sys
import pickle
import logging
from pathlib import Path
import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from core.types import FrameObservation
from core.utils import (
    refine_cube_mask, camera_matrix,
)
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.geometry_pnp import line_angle_bucket

VIDEO = str(_ROOT.parent / "finaltest.MOV")
KP_MODEL = _ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _ROOT / "test" / "color_analysis" / "mahal_params.json"
PKL_DIR = _ROOT / "Vedio_beam_search" / "output" / "test3"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("patch_axis")


def main():
    logger.info("加载模型...")
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    cap = cv2.VideoCapture(VIDEO)
    logger.info("模型就绪")

    pkl_paths = sorted(PKL_DIR.glob("f*_data.pkl"))
    patched = 0
    skipped = 0
    failed = 0

    for pkl_path in pkl_paths:
        # 检查是否已有 axis
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        if 'axis' in data and 'theta1_deg' in data:
            skipped += 1
            continue

        frame_id = data['frame_id']
        logger.info(f"f{frame_id} 补丁中...")

        # 读视频帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, img_bgr = cap.read()
        if not ret or img_bgr is None:
            logger.warning(f"  f{frame_id} 读取视频失败")
            failed += 1
            continue

        H, W = img_bgr.shape[:2]
        obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr,
                               image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))

        # Module A
        detector.process(obs)
        if obs.cube_bbox is None:
            logger.warning(f"  f{frame_id} 检测失败")
            failed += 1
            continue

        xb, yb, wb, hb = obs.cube_bbox
        if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
            failed += 1
            continue

        # Module B
        segmenter.process(obs)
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

        # Module C: Pose (传原始 rvec/tvec 作为初值, 避免收敛到不同局部最优)
        sol = solve_pose_color_aware(
            data['centers_2d'], data['corners_2d'],
            hsegs if len(hsegs) > 0 else None,
            hbuck if len(hbuck) > 0 else None,
            obs.cube_bbox, obs.image_bgr, K,
            mahal_params_path=str(COLOR_STATS),
            w_center=1.0, w_corner=1.0, max_nfev=80,
            rvec0=data.get('rvec'),
            tvec0=data.get('tvec'),
        )
        if sol['rvec'] is None:
            logger.warning(f"  f{frame_id} 姿态求解失败")
            failed += 1
            continue

        # 写入完整姿态 (rvec/tvec 与 axis/theta 联合优化, 需保持一致)
        data['rvec'] = sol['rvec'].copy()
        data['tvec'] = sol['tvec'].copy()
        data['axis'] = sol.get('axis', 'z')
        data['theta1_deg'] = sol['theta1_deg']
        data['theta2_deg'] = sol['theta2_deg']
        with open(pkl_path, 'wb') as f:
            pickle.dump(data, f)

        patched += 1
        logger.info(f"  f{frame_id} → axis={data['axis']} "
                    f"theta=({data['theta1_deg']:+.1f}, {data['theta2_deg']:+.1f})")

    cap.release()
    logger.info(f"完成: 补丁 {patched} 帧, 跳过 {skipped} (已有), 失败 {failed}")


if __name__ == "__main__":
    main()
