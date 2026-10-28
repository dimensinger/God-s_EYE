"""逐帧感知管线封装: 按帧间隔采样视频, 运行 A→B→C→D."""

from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from core.pipeline.observation import FrameObservation
from core.module_c_pose.top16_solver import Top16GeometrySolver
from core.shared.video_reader import VideoReader
from core.temporal.beam_core.beam_search import is_frame_reliable


class PipelineRunner:
    """封装逐帧感知管线, 按帧间隔采样.

    复用与 StateSyncAgent 相同的 detector / segmenter / synthesizer 实例.
    """

    def __init__(self, detector, segmenter, synthesizer, K: np.ndarray,
                 mahal_params_path: str = ""):
        self.detector = detector
        self.segmenter = segmenter
        self.synthesizer = synthesizer
        self.K = K
        self.mahal_params_path = mahal_params_path
        self.geometry_solver = Top16GeometrySolver(K)
        self._prev_rvec: Optional[np.ndarray] = None
        self._prev_tvec: Optional[np.ndarray] = None
        self._prev_solved_id: Optional[int] = None

    def process_frames_at_interval(self, video_path: str,
                                   frame_interval: int = 3,
                                   max_frames: Optional[int] = None,
                                   ) -> List[FrameObservation]:
        """按帧间隔采样视频, 每帧运行 A→B→C→D.

        Args:
            video_path: 视频文件路径.
            frame_interval: 采样间隔 (每隔 N 帧取一帧).
            max_frames: 最多采样帧数 (None = 不限制).

        Returns:
            成功解析的 FrameObservation 列表.
            感知失败的帧被跳过.
        """
        cap = VideoReader(str(video_path))
        if not cap.isOpened():
            cap.release()
            return []

        self._prev_rvec = None
        self._prev_tvec = None
        self._prev_solved_id = None

        observations: List[FrameObservation] = []
        raw_frame_id = 0
        sampled_id = 0

        while True:
            ret, img_bgr = cap.read()
            if not ret or img_bgr is None:
                break

            if max_frames is not None and sampled_id >= max_frames:
                break

            # 按间隔采样
            if raw_frame_id % frame_interval != 0:
                raw_frame_id += 1
                continue

            obs = self._process_single_frame(raw_frame_id, img_bgr)
            if obs is not None and obs.rvec is not None and obs.colors_array is not None:
                observations.append(obs)

            sampled_id += 1
            raw_frame_id += 1

        cap.release()
        self.geometry_solver.close()
        return observations

    def process_frames_adaptive(
        self,
        video_path: str,
        base_step: int = 3,
        max_frames: Optional[int] = None,
        min_centers: int = 2,
        min_corners: int = 5,
        max_skip_ratio: float = 2.0,
        return_all: bool = False,
    ) -> List[FrameObservation]:
        """自适应关键帧采样: 基于可靠帧检测的动态步长调整.

        算法:
            step = base_step
            对每个采样位置:
              处理帧 → 检查 is_frame_reliable()
              可靠: 加入结果, step 重置为 base_step
              不可靠: step += 1, 继续下一帧
              step > base_step * max_skip_ratio: 强制采样 (降级)

        Args:
            video_path: 视频文件路径.
            base_step: 基础采样步长 (默认 3).
            max_frames: 最多可靠帧数.
            min_centers: 可靠帧最小中心点数.
            min_corners: 可靠帧最小角点数.
            max_skip_ratio: 最大步长倍数 (如 2.0 表示最多跳过 6 帧).
            return_all: True 时也返回不可靠帧 (用于日志).

        Returns:
            FrameObservation 列表 (可靠帧, 含 frame_id 携带原始帧索引).
        """
        cap = VideoReader(str(video_path))
        if not cap.isOpened():
            cap.release()
            return []

        self._prev_rvec = None
        self._prev_tvec = None
        self._prev_solved_id = None

        observations: List[FrameObservation] = []
        raw_frame_id = 0
        sampled_id = 0
        step = base_step
        max_skip = int(base_step * max_skip_ratio)
        consecutive_unreliable = 0

        while True:
            ret, img_bgr = cap.read()
            if not ret or img_bgr is None:
                break

            if max_frames is not None and sampled_id >= max_frames:
                break

            # 按当前步长采样
            if raw_frame_id % step != 0:
                raw_frame_id += 1
                continue

            obs = self._process_single_frame(raw_frame_id, img_bgr)
            raw_frame_id += 1

            if obs is None or obs.rvec is None or obs.colors_array is None:
                # 感知失败, 增加步长
                step += 1
                if step > max_skip:
                    step = base_step
                continue

            reliable = is_frame_reliable(obs, min_centers=min_centers,
                                         min_corners=min_corners)

            if reliable:
                observations.append(obs)
                sampled_id += 1
                step = base_step
                consecutive_unreliable = 0
            else:
                consecutive_unreliable += 1
                if return_all:
                    observations.append(obs)
                    sampled_id += 1
                if consecutive_unreliable >= max_skip:
                    # 降级: 强制使用当前帧
                    if not return_all:
                        observations.append(obs)
                        sampled_id += 1
                    step = base_step
                    consecutive_unreliable = 0
                else:
                    step += 1

        cap.release()
        self.geometry_solver.close()
        return observations

    def _process_single_frame(self, frame_id: int,
                               img_bgr: np.ndarray) -> Optional[FrameObservation]:
        """对单帧运行 A→B→C→D, 返回 FrameObservation 或 None."""
        H, W = img_bgr.shape[:2]
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        obs = FrameObservation(frame_id=frame_id, image_bgr=img_bgr, image_gray=img_gray)

        # Module A: Detector
        self.detector.process(obs)
        if obs.cube_bbox is None:
            return None
        xb, yb, wb, hb = obs.cube_bbox
        if wb <= 0 or hb <= 0 or min(wb, hb) < 10:
            return None

        # Module B: Segmenter
        self.segmenter.process(obs)
        if obs.cube_mask is None:
            if obs.cube_bbox is not None:
                # Fallback: seg 模型未检测到魔方, 用 bbox 生成粗掩码
                xb, yb, wb, hb = obs.cube_bbox
                mask = np.zeros((H, W), dtype=np.uint8)
                mask[yb:yb + hb, xb:xb + wb] = 255
                obs.cube_mask = mask
            else:
                return None

        # Module C：每帧独立检索Top16，统一可靠性门控。
        self.geometry_solver.process(obs)
        if obs.rvec is None or not obs.pose_reliability['reliable']:
            return None

        # Module D: Color extraction
        self.synthesizer.process(obs)

        return obs
