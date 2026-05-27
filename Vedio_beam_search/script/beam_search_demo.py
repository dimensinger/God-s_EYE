"""束搜索 MVP 演示: 使用真实视频 IMG_1106.MOV 第一秒检测 L 操作.

用法:
    conda activate cube_visualization
    cd /Users/tcy/Documents/God_s_EyE/Vedio_beam_search
    python script/beam_search_demo.py

场景:
    - 视频: Vedio_visualization/IMG_1106.MOV
    - 打乱: L D L' D' L' F L2 D' L' D' L D L' F'
    - 第一秒玩家做了 L 操作
    - 帧间隔 = 3 帧
    - 贪心模式 (N=1)
"""

import sys
import logging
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

from engine.cube_state import CubeStateEngine
from beam_core.state_sync import StateSyncAgent, parse_scramble
from beam_core.beam_search import run_beam_search
from beam_core.pipeline_runner import PipelineRunner
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.utils import camera_matrix

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
SCRAMBLE = "L D L' D' L' F L2 D' L' D' L D L' F'"
VIDEO_PATH = str(PROJECT_ROOT / "Vedio_visualization" / "IMG_1106.MOV")
FRAME_INTERVAL = 3
MAX_SAMPLED_FRAMES = 200   # 覆盖全部 332 帧 (332/3 ≈ 111)

KP_MODEL = PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("beam_search_demo")


def main():
    print("=" * 60)
    print("  Beam Search MVP — 真实视频 L 操作检测")
    print("=" * 60)

    # ----------------------------------------------------------------
    # 1. 加载模型
    # ----------------------------------------------------------------
    print("\n[1] 加载模型...")

    cap_tmp = cv2.VideoCapture(VIDEO_PATH)
    if not cap_tmp.isOpened():
        print(f"  错误: 无法打开视频 {VIDEO_PATH}")
        sys.exit(1)
    W = int(cap_tmp.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap_tmp.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_tmp.release()

    K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)
    print(f"  分辨率: {W}x{H}")

    detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
    segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
    synthesizer = BitboardSynthesizer(
        K=K,
        color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None,
    )
    print("  模型加载完成")

    # ----------------------------------------------------------------
    # 2. 初始状态校验
    # ----------------------------------------------------------------
    print("\n[2] 初始状态校验...")
    agent = StateSyncAgent(detector, segmenter, synthesizer, K,
                           mahal_params_path=str(COLOR_STATS))
    result = agent.verify(SCRAMBLE, VIDEO_PATH)

    if result.cube_engine is None:
        print("  错误: 校验失败, 无 cube_engine")
        sys.exit(1)

    initial_state = result.cube_engine
    n_visible = result.n_visible
    n_matched = result.n_matched
    print(f"  一致性: {result.match_rate*100:.1f}%  ({n_matched}/{n_visible})")

    mismatch_count = n_visible - n_matched
    if mismatch_count > 3:
        print(f"  ⚠ 警告: 初始状态不匹配数 {mismatch_count} > 3, 仍继续")

    # ----------------------------------------------------------------
    # 3. 采样视频帧
    # ----------------------------------------------------------------
    print(f"\n[3] 采样视频帧 (间隔={FRAME_INTERVAL}, 最多 {MAX_SAMPLED_FRAMES} 帧)...")
    runner = PipelineRunner(detector, segmenter, synthesizer, K,
                            mahal_params_path=str(COLOR_STATS))
    observations = runner.process_frames_at_interval(
        VIDEO_PATH,
        frame_interval=FRAME_INTERVAL,
        max_frames=MAX_SAMPLED_FRAMES,
    )
    print(f"  成功采样 {len(observations)} 帧")
    for obs in observations:
        n_vis = sum(1 for c in obs.colors_array if c != 7) if obs.colors_array else 0
        print(f"    frame={obs.frame_id:3d}  visible={n_vis}/54"
              f"  theta=({obs.theta1_deg:+.1f}, {obs.theta2_deg:+.1f})")

    if len(observations) < 2:
        print("  错误: 至少需要 2 帧")
        sys.exit(1)

    # ----------------------------------------------------------------
    # 4. 诊断: 打印前几帧的颜色对比
    # ----------------------------------------------------------------
    print(f"\n[4] 诊断 — 初始状态 vs 首帧观测 颜色对比...")
    print("-" * 60)

    from beam_core.state_sync import FACE_NAMES, FACE_RANGES
    from beam_core.beam_search import compute_visible_facelets

    init_colors = initial_state.get_all_facelets()
    obs0 = observations[0]
    vis0 = compute_visible_facelets(obs0.rvec) if obs0.rvec is not None else list(range(54))

    print(f"\n  Frame 0 可见面元: {len(vis0)} 个")
    for fname, frange in zip(FACE_NAMES, FACE_RANGES):
        f_vis = [i for i in frange if i in vis0]
        if f_vis:
            f_m = sum(1 for i in f_vis
                      if obs0.colors_array[i] != 7
                      and init_colors[i] != 7
                      and obs0.colors_array[i] == init_colors[i])
            f_t = sum(1 for i in f_vis
                      if obs0.colors_array[i] != 7 and init_colors[i] != 7)
            print(f"    {fname}面: {f_m}/{f_t} 匹配")
            print(f"      逻辑: {[init_colors[i] for i in f_vis]}")
            print(f"      观测: {[obs0.colors_array[i] for i in f_vis]}")

    # 对比 expand 后的第一个候选
    from beam_core.beam_search import expand_states
    expansions = expand_states(initial_state)
    print(f"\n  Frame 0→1 各候选得分 (共{len(expansions)}个):")
    for action, state in expansions:
        sc = sum(1 for i in vis0
                 if obs0.colors_array[i] != 7
                 and state.get_all_facelets()[i] != 7
                 and obs0.colors_array[i] == state.get_all_facelets()[i])
        action_str = action if action else "None"
        if sc > 0 or len(expansions) <= 15:
            print(f"    {action_str:4s}: score={sc}")

    print(f"\n  注: 初始状态本身应匹配帧0 (no-op)"
          f" — 如果初始状态对帧0得分也很低, 说明感知管线颜色分配有误")

    # ----------------------------------------------------------------
    # 5. 束搜索 (贪心 N=1)
    # ----------------------------------------------------------------
    print(f"\n[5] 束搜索 (贪心 N=1)...")
    print("-" * 60)

    beam_result = run_beam_search(
        observations,
        initial_state,
        K=K,
        beam_width=1,
        greedy=True,
        verbose=True,
    )

    # ----------------------------------------------------------------
    # 6. 结果
    # ----------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  结果")
    print("=" * 60)

    final_path = beam_result.final_path[-1].get_path() if beam_result.final_path else []
    print(f"\n  最终路径:  {' '.join(final_path) if final_path else '(空)'}")
    print(f"  路径长度:  {len(final_path)}")
    print(f"  累计得分:  {beam_result.final_path[-1].cumulative_score:.0f}"
          if beam_result.final_path else "")

    # 检查是否检测到 L
    has_L = 'L' in final_path or "L'" in final_path
    if has_L:
        l_actions = [a for a in final_path if a in ('L', "L'")]
        print(f"\n  ✓ 检测到 L 操作: {l_actions}")
    else:
        print(f"\n  ✗ 未检测到 L 操作")

    # 每帧详情
    print(f"\n  逐帧详情:")
    for log in beam_result.per_frame_logs:
        action_str = log['top_action'] if log['top_action'] else 'None'
        print(f"    Frame {log['frame']:2d}:  action={action_str:4s}"
              f"  score={log['top_score']:.0f}  cum={log['top_cumulative']:.0f}")

    print("\n  完成.")


if __name__ == "__main__":
    main()
