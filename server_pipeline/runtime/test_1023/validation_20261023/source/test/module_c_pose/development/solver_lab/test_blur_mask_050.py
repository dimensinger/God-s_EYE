"""仅针对 batch/015 的几帧, 画出 blur_mask 叠加。

思路 (per-pixel 边缘响应):
    1. 先用 refine_cube_mask 修一下 cube_mask
    2. Laplacian(gray) → 取绝对值
    3. 在每个像素的邻域内取 **|Laplacian| 的最大值** (cv2.dilate, MAX_KSIZE×MAX_KSIZE)
       清晰魔方贴片边会留下高 |Laplacian| 尖峰; 模糊后被涂平。
       看"最强边",不是"边的总和"——避免被键盘文字这种高边密度区域带偏。
    4. blur_mask = (local_max < EDGE_ABS_THRESH) & refined_cube_mask
       用绝对阈值, 不依赖背景, 不依赖魔方自身分布。
    5. 形态学闭操作去散点
    6. 画到原图上 (红色半透明 = 模糊), 同时输出热图 debug 文件

运行:
    conda activate cube_visualization
    python test/module_c_pose/development/solver_lab/test_blur_mask_050.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from test.module_a_detection.history.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.shared import refine_cube_mask


BATCH_DIR = Path(
    "/Users/tcy/Documents/God_s_EyE/Rubiks_RealDatalabel_Pipeline/02_workspace/batch/015"
)
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = Path(__file__).resolve().parent
FRAME_INDICES = [50, 100, 175]

# --- blur 检测参数 ---
LAP_KSIZE = 3            # Laplacian 卷积核
MAX_KSIZE = 81           # 邻域 max 池化窗口 (奇数), 需 > 一颗贴片宽度以保证窗内含边
EDGE_ABS_THRESH = 60.0   # |Laplacian| 绝对阈值: 局部最大若低于此则视作"无尖峰" → 模糊
CLOSE_KSIZE = 11         # 闭操作核 (清掉细小斑点)


def compute_blur_mask(image_gray, cube_region_mask):
    """识别 cube_region_mask 内"局部找不到尖峰边"的区域 = 模糊。

    用局部 |Laplacian| 的最大值做信号, 绝对阈值。
    清晰边总有 |Lap| 尖峰; 模糊后涂平, 局部最大值随之下降。
    """
    g = image_gray.astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=LAP_KSIZE)
    abs_lap = np.abs(lap)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (MAX_KSIZE, MAX_KSIZE))
    local_max = cv2.dilate(abs_lap, kernel)

    blur = ((local_max < EDGE_ABS_THRESH) & (cube_region_mask > 0)).astype(np.uint8) * 255

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KSIZE, CLOSE_KSIZE))
    blur = cv2.morphologyEx(blur, cv2.MORPH_CLOSE, close_k)
    return blur, local_max


def _hud(img, lines):
    for i, line in enumerate(lines):
        y = 28 + i * 24
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def main():
    imgs = sorted(BATCH_DIR.glob("*.jpg"))
    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25)
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25)

    for idx in FRAME_INDICES:
        if idx >= len(imgs):
            print(f"frame {idx} 超出 {len(imgs)} 张, skip")
            continue
        img_path = imgs[idx]
        img_bgr = cv2.imread(str(img_path))
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        obs = FrameObservation(frame_id=idx, image_bgr=img_bgr, image_gray=img_gray)
        detector.process(obs)
        segmenter.process(obs)
        if obs.cube_mask is None:
            print(f"frame {idx} 无 cube_mask, skip")
            continue

        refined = refine_cube_mask(img_bgr, obs.cube_mask, obs.cube_bbox)
        blur_mask, local_max = compute_blur_mask(img_gray, refined)

        vis = img_bgr.copy()
        overlay = vis.copy()
        overlay[blur_mask > 0] = (0, 0, 255)
        vis = cv2.addWeighted(overlay, 0.45, vis, 0.55, 0)

        contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
        bcontours, _ = cv2.findContours(blur_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, bcontours, -1, (0, 255, 255), 2)

        cube_area = int((refined > 0).sum())
        blur_area = int((blur_mask > 0).sum())
        pct = blur_area / max(cube_area, 1) * 100
        # 调试: 看魔方内 local_max 的分布
        in_cube = local_max[refined > 0]
        if in_cube.size > 0:
            p10, p50, p90 = np.percentile(in_cube, [10, 50, 90])
        else:
            p10 = p50 = p90 = float("nan")
        _hud(vis, [
            f"frame {idx:03d}  blur_mask overlay (red)",
            f"green = refined_cube_mask, yellow = blur contour",
            f"max_k={MAX_KSIZE}, thresh={EDGE_ABS_THRESH:.0f} (|Lap| local max)",
            f"in-cube |Lap|max  p10/p50/p90 = {p10:.1f}/{p50:.1f}/{p90:.1f}",
            f"blur / cube = {blur_area}/{cube_area} ({pct:.1f}%)",
        ])

        out_path = OUT_DIR / f"blur_{idx:03d}_{img_path.stem[-12:]}.jpg"
        cv2.imwrite(str(out_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        # debug: 输出局部最大 |Laplacian| 的热图, 方便调阈值
        heat_norm = np.clip(local_max / max(float(p90), 1.0) * 255, 0, 255).astype(np.uint8)
        heat = cv2.applyColorMap(heat_norm, cv2.COLORMAP_INFERNO)
        heat_path = OUT_DIR / f"blur_{idx:03d}_heat.jpg"
        cv2.imwrite(str(heat_path), heat, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        print(f"[{idx:03d}] |Lap|max p10/50/90 = {p10:.1f}/{p50:.1f}/{p90:.1f}  thresh={EDGE_ABS_THRESH:.0f}  blur/cube = {blur_area}/{cube_area} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
