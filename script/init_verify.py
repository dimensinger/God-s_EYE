"""初始化校验脚本: 验证打乱公式与视频首帧的一致性.

用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/Vedio_beam_search
    python script/init_verify.py

配置:
    SCRAMBLE: WCA 打乱公式
    VIDEO_PATH: 视频文件路径
    OUT_DIR: 可视化输出目录
"""

import sys
from pathlib import Path

import cv2
import numpy as np

# 固定随机种子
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

from beam_core.state_sync import StateSyncAgent, VerificationResult, parse_scramble
from beam_core.visualizer import (
    draw_unfolded_net, draw_e2e_visualization, draw_comparison_grid,
    COLOR_NAMES, FACE_NAMES, FACE_RANGES,
)
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.bitboard_synthesizer import BitboardSynthesizer, COLOR_NAMES as CN
from core.utils import camera_matrix

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
SCRAMBLE = "L D L' D' L' F L2 D' L' D' L D L' F'"
VIDEO_PATH = str(PROJECT_ROOT / "Vedio_visualization" / "IMG_1106.MOV")
OUT_DIR = PROJECT_ROOT / "output"
OUT_DIR.mkdir(exist_ok=True)

# 模型路径
KP_MODEL = PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"


def print_color_grid(colors, title="Color Grid"):
    """打印 6 面颜色网格到终端."""
    print(f"\n  {title}:")
    for fname, frange in zip(FACE_NAMES, FACE_RANGES):
        row = [CN.get(colors[i], '?')[:1] for i in frange]
        print(f"    {fname}: {' '.join(row[0:3])} | {' '.join(row[3:6])} | {' '.join(row[6:9])}")


def save_img(img, name):
    path = str(OUT_DIR / name)
    cv2.imwrite(path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"  已保存: {path}")
    return path


def main():
    print("=" * 64)
    print("  初始化与状态校验 Agent")
    print("=" * 64)

    # ----------------------------------------------------------------
    # 0. 解析打乱公式
    # ----------------------------------------------------------------
    moves = parse_scramble(SCRAMBLE)
    print(f"\n  打乱公式: {' '.join(moves)}")
    print(f"  步数: {len(moves)}")

    # ----------------------------------------------------------------
    # 1. 初始化感知管线
    # ----------------------------------------------------------------
    print("\n[1] 加载模型...")

    # 先获取视频分辨率 → 计算 K
    cap_tmp = cv2.VideoCapture(VIDEO_PATH)
    if not cap_tmp.isOpened():
        print(f"  错误: 无法打开视频 {VIDEO_PATH}")
        sys.exit(1)
    W_tmp = int(cap_tmp.get(cv2.CAP_PROP_FRAME_WIDTH))
    H_tmp = int(cap_tmp.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_tmp.release()
    K = camera_matrix(W_tmp, H_tmp, focal_mm=13.0, sensor_h_mm=24.0)

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(
        K=K,
        color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )

    print(f"  视频分辨率: {W_tmp}×{H_tmp}")
    print(f"  相机矩阵 K:\n{K}")

    # ----------------------------------------------------------------
    # 2. 执行校验
    # ----------------------------------------------------------------
    print("\n[2] 执行校验...")
    agent = StateSyncAgent(detector, segmenter, synthesizer, K,
                           mahal_params_path=str(COLOR_STATS))
    result = agent.verify(SCRAMBLE, VIDEO_PATH)

    # ----------------------------------------------------------------
    # 3. 输出结果
    # ----------------------------------------------------------------
    print("\n" + "=" * 64)
    print("  校验结果")
    print("=" * 64)

    print(f"\n  一致性: {result.match_rate * 100:.1f}%  (1.0 = 无矛盾)")
    print(f"  可见面元: {result.n_visible}/54")
    print(f"  无矛盾数: {result.n_matched}/{result.n_visible}")
    print(f"  校验结果: {'✓ 通过 (无矛盾)' if result.success else '✗ 未通过 (存在矛盾)'}")

    if result.virtual_colors:
        print_color_grid(result.virtual_colors, "虚拟状态 (Scramble)")
    if result.observed_colors:
        print_color_grid(result.observed_colors, "观测状态 (Perception)")

    if result.diff_report:
        print(f"\n{result.diff_report}")

    # ----------------------------------------------------------------
    # 4. 可视化输出
    # ----------------------------------------------------------------
    print("\n[3] 生成可视化...")

    # 4a. 虚拟状态展开图
    net_img = draw_unfolded_net(result.virtual_colors, title="Virtual State (Scramble)")
    save_img(net_img, "01_virtual_net.jpg")

    # 4b. 感知 E2E 可视化
    if result.frame_obs is not None and result.frame_obs.rvec is not None:
        e2e_img = draw_e2e_visualization(result.frame_obs, K,
                                         title="Observed (Perception First Frame)")
        save_img(e2e_img, "02_perception_e2e.jpg")

    # 4c. 对比网格
    comp_img = draw_comparison_grid(result, K)
    save_img(comp_img, "03_comparison_grid.jpg")

    # 4d. 如果观测成功, 单独保存观测展开图 (使用感知颜色)
    if result.observed_colors and any(c != 7 for c in result.observed_colors):
        obs_colors = list(result.observed_colors)
        obs_colors[27:30], obs_colors[33:36] = obs_colors[33:36], obs_colors[27:30]
        obs_net = draw_unfolded_net(obs_colors,
                                    title="Observed State (Perception)")
        save_img(obs_net, "04_observed_net.jpg")

    print("\n  完成。")


if __name__ == "__main__":
    main()
