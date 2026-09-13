"""可视化 Module A (YOLODetector) + Module B (YOLOCubeSegmenter) 副作用结果。

流程:
    1. 选 4 张 batch/015 内的图,覆盖不同遮挡程度。
    2. 对每张图实例化 FrameObservation 数据总线,依次调用 A.process / B.process。
    3. 直接读取 obs 上被副作用修改的字段 (cube_bbox / centers_2d / corners_2d / cube_mask)。
    4. 把这些字段渲染到原图上,保存至本目录。

运行:
    conda activate cube_visualization
    python test/module_a_detection/integration/module_ab/test_module_ab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

# 把项目根目录加入 sys.path, 以便 import core
PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.pipeline.observation import FrameObservation
from core.module_a_detection.detector_yolo import YOLODetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter


# --- 路径配置 ---
BATCH_DIR = Path(
    "/Users/tcy/Documents/God_s_EyE/Rubiks_RealDatalabel_Pipeline/02_workspace/batch/015"
)
KP_MODEL = PROJECT_ROOT / "models/keypoint_detection/keydetection.pt"
SEG_MODEL = PROJECT_ROOT / "models/segmentation/seg_best.pt"
OUT_DIR = Path(__file__).resolve().parent

# 选 4 张, 覆盖不同帧位 (遮挡轻重)
SAMPLE_INDICES = [0, 50, 100, 150]


def draw_overlay(img: np.ndarray, obs: FrameObservation) -> np.ndarray:
    """把 obs 上副作用写入的字段叠加到 img 上, 返回新图。"""
    vis = img.copy()
    H, W = vis.shape[:2]

    # ---- 1) cube_mask: 半透明绿色叠加 + 轮廓线 ----
    if obs.cube_mask is not None:
        overlay = vis.copy()
        mask_bool = obs.cube_mask > 0
        overlay[mask_bool] = (80, 200, 80)
        vis = cv2.addWeighted(overlay, 0.40, vis, 0.60, 0)
        contours, _ = cv2.findContours(
            obs.cube_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)

    # ---- 2) cube_bbox: 黄色矩形 ----
    if obs.cube_bbox is not None:
        x, y, w, h = obs.cube_bbox
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(
            vis, "cube", (x, max(0, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2,
        )

    # ---- 3) centers_2d: 品红色实心圆 + 序号 ----
    if obs.centers_2d is not None:
        for i, (cx, cy) in enumerate(obs.centers_2d):
            cv2.circle(vis, (int(cx), int(cy)), 8, (255, 0, 255), -1)
            cv2.circle(vis, (int(cx), int(cy)), 9, (255, 255, 255), 1)
            cv2.putText(
                vis, f"c{i}", (int(cx) + 10, int(cy) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1,
            )

    # ---- 4) corners_2d: 红色实心圆 + 序号 ----
    if obs.corners_2d is not None:
        for i, (cx, cy) in enumerate(obs.corners_2d):
            cv2.circle(vis, (int(cx), int(cy)), 6, (0, 0, 255), -1)
            cv2.circle(vis, (int(cx), int(cy)), 7, (255, 255, 255), 1)
            cv2.putText(
                vis, f"v{i}", (int(cx) + 8, int(cy) - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 255), 1,
            )

    # ---- 5) HUD 文字 ----
    hud_lines = [
        f"frame_id={obs.frame_id}",
        f"cube_bbox={obs.cube_bbox}",
        f"centers_2d={'None' if obs.centers_2d is None else obs.centers_2d.shape}",
        f"corners_2d={'None' if obs.corners_2d is None else obs.corners_2d.shape}",
        f"cube_mask={'None' if obs.cube_mask is None else f'{obs.cube_mask.shape} px>{int((obs.cube_mask>0).sum())}'}",
    ]
    for i, line in enumerate(hud_lines):
        y = 24 + i * 22
        cv2.putText(vis, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(vis, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # ---- 6) 图例 ----
    legend = [
        ("yellow box", "cube_bbox", (0, 255, 255)),
        ("green fill", "cube_mask", (80, 200, 80)),
        ("magenta dot", "centers_2d", (255, 0, 255)),
        ("red dot", "corners_2d", (0, 0, 255)),
    ]
    y0 = H - 24 * len(legend) - 8
    for i, (sym, name, col) in enumerate(legend):
        y = y0 + i * 24
        cv2.rectangle(vis, (12, y - 12), (32, y + 4), col, -1)
        cv2.putText(
            vis, f"{sym} = {name}", (40, y + 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3,
        )
        cv2.putText(
            vis, f"{sym} = {name}", (40, y + 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
        )

    return vis


def main() -> None:
    imgs = sorted(BATCH_DIR.glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"未在 {BATCH_DIR} 找到 .jpg 文件")

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25)
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.25)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for idx in SAMPLE_INDICES:
        img_path = imgs[idx]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"[跳过] 无法读取 {img_path}")
            continue
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        obs = FrameObservation(frame_id=idx, image_bgr=img_bgr, image_gray=img_gray)

        # === Module A: 关键点检测 (副作用) ===
        detector.process(obs)

        # === Module B: 魔方实例分割 (副作用) ===
        segmenter.process(obs)

        # === 从 obs 读回字段并打印 ===
        print(f"\n[{idx:03d}] {img_path.name}")
        print(f"  cube_bbox  : {obs.cube_bbox}")
        print(f"  centers_2d : {None if obs.centers_2d is None else obs.centers_2d.shape}")
        print(f"  corners_2d : {None if obs.corners_2d is None else obs.corners_2d.shape}")
        print(
            "  cube_mask  : "
            + (
                "None"
                if obs.cube_mask is None
                else f"{obs.cube_mask.shape} ({int((obs.cube_mask > 0).sum())} px > 0)"
            )
        )

        # === 渲染并保存 ===
        vis = draw_overlay(img_bgr, obs)
        out_path = OUT_DIR / f"frame_{idx:03d}_{img_path.stem[-12:]}.jpg"
        cv2.imwrite(str(out_path), vis)
        print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
