"""用 PyAV + zscale 正确解码 HDR 视频, 跑 10 帧 A→B→C→D 测试."""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import time
import pickle
import logging
import numpy as np
import av
import cv2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("test_pyav")

from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.types import FrameObservation
from core.utils.cube_model import camera_matrix, compute_unreliable_layers
from core.utils.mask_refiner import refine_cube_mask
from run import _draw_diagnostic

VIDEO_PATH = str(_ROOT / "Vedio/test_Vedio/单手.MOV")
OUT_DIR = _ROOT / "output/pyav_test"
MAHAL_PARAMS = str(_ROOT / "test/color_analysis/mahal_params.json")
KP_MODEL = str(_ROOT / "models/keypoint_detection/keydetection.pt")
SEG_MODEL = str(_ROOT / "models/segmentation/seg_best.pt")

# 测试 10 帧: 每 140 帧取一帧, 确保覆盖包括 f1350 附近的帧
TEST_FIDS = [0, 135, 270, 405, 540, 675, 810, 945, 1080, 1350]

OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # ── 加载模型 ──
    logger.info("加载 YOLO 模型...")
    detector = YOLODetector(KP_MODEL, conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(SEG_MODEL, conf_threshold=0.1, device="mps")

    # ── 打开视频 (PyAV + zscale HDR→SDR) ──
    logger.info("打开视频 (PyAV + zscale BT.2020/HLG → BT.709)...")
    container = av.open(VIDEO_PATH)
    vs = container.streams.video[0]

    # 解码所有帧到列表 (PyAV swscale 内部读取色彩元数据做 BT.2020/HLG→RGB)
    all_frames_bgr = {}  # fid → BGR numpy array
    for i, frame in enumerate(container.decode(vs)):
        frame_rgb = frame.to_ndarray(format="rgb24")  # swscale 自动色域转换
        all_frames_bgr[i] = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        if len(all_frames_bgr) >= max(TEST_FIDS) + 1:
            break
    container.close()

    H, W = all_frames_bgr[0].shape[:2]
    K_arr = camera_matrix(W, H, 13.0, 24.0)
    logger.info(f"分辨率: {W}x{H}, 解码帧数: {len(all_frames_bgr)}")

    # ── 逐帧 A→B→C→D ──
    results = []
    for fid in TEST_FIDS:
        img_bgr = all_frames_bgr[fid]
        logger.info(f"--- f{fid} ---")

        # A: YOLO 检测
        obs = FrameObservation(
            frame_id=fid, image_bgr=img_bgr,
            image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
        )
        detector.process(obs)
        if obs.cube_bbox is None:
            logger.warning(f"  A 失败 (无 cube bbox)")
            continue

        # B: 分割
        segmenter.process(obs)
        if obs.cube_mask is None:
            logger.warning(f"  B 失败 (无 mask)")
            continue

        # 细化 mask
        if obs.corners_2d is not None and len(obs.corners_2d) >= 4:
            try:
                obs.cube_mask = refine_cube_mask(
                    img_bgr, obs.cube_mask, obs.cube_bbox, obs.corners_2d,
                )
            except Exception:
                pass

        # C: 位姿
        sol = solve_pose_color_aware(
            obs.centers_2d, obs.corners_2d,
            None, None, obs.cube_bbox, img_bgr, K_arr,
            mahal_params_path=MAHAL_PARAMS,
            w_center=1.0, w_corner=1.0, max_nfev=80,
            parallel_axes=False,
        )
        if sol['rvec'] is None:
            logger.warning(f"  C 失败 (无解)")
            continue

        obs.rvec = sol['rvec']
        obs.tvec = sol['tvec']
        obs.axis = sol.get('axis', 'z')
        obs.theta1_deg = sol['theta1_deg']
        obs.theta2_deg = sol['theta2_deg']

        obs.unreliable_layers = compute_unreliable_layers(
            obs.axis, obs.rvec, obs.tvec, K_arr, obs.corners_2d,
        )

        # D: 位板合成
        synthesizer = BitboardSynthesizer(K_arr, color_stats_path=MAHAL_PARAMS)
        try:
            synthesizer.process(obs)
        except Exception as e:
            logger.warning(f"  D 失败: {e}")
            continue

        if obs.colors_array is None:
            logger.warning(f"  D 无输出")
            continue

        ca = list(obs.colors_array)
        names = {0: 'W', 1: 'Y', 2: 'G', 3: 'B', 4: 'R', 5: 'O', 7: '?'}
        t1 = obs.theta1_deg or 0
        t2 = obs.theta2_deg or 0
        logger.info(
            f"  axis={obs.axis} t1={t1:.1f} t2={t2:.1f} "
            f"R={ca.count(4)} O={ca.count(5)} UNK={ca.count(7)}"
        )
        if fid == 1350:
            logger.info(f"  D-face: {''.join(names[c] for c in ca[9:18])}")

        # 保存 PKL + 诊断图
        data = {
            'frame_id': fid,
            'colors_array': ca,
            'rvec': obs.rvec.copy(),
            'tvec': obs.tvec.copy(),
            'centers_2d': obs.centers_2d.copy() if obs.centers_2d is not None else None,
            'corners_2d': obs.corners_2d.copy() if obs.corners_2d is not None else None,
            'axis': obs.axis,
            'theta1_deg': obs.theta1_deg,
            'theta2_deg': obs.theta2_deg,
        }
        with open(OUT_DIR / f"f{fid}_data.pkl", 'wb') as f:
            pickle.dump(data, f)
        _draw_diagnostic(obs, img_bgr, K_arr, OUT_DIR / "diagnostics")
        results.append(fid)

    # ── 汇总 ──
    logger.info(f"完成: {len(results)}/{len(TEST_FIDS)} 帧有效 ({results})")
    with open(OUT_DIR / "frame_index.txt", 'w') as f:
        f.write(','.join(str(r) for r in results))


if __name__ == "__main__":
    main()
