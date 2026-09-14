"""逐帧感知管线封装: 按帧间隔采样视频, 运行 A→B→C→D."""

from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from core.pipeline.observation import FrameObservation
from core.shared import refine_cube_mask, compute_unreliable_layers
from core.module_c_pose.geometry_pnp import line_angle_bucket
from core.module_c_pose.geometry_pnp_color import solve_pose_color_aware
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
        cap = cv2.VideoCapture(str(video_path))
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
        cap = cv2.VideoCapture(str(video_path))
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

        # Mask refine
        obs.cube_mask = refine_cube_mask(
            obs.image_bgr, obs.cube_mask, obs.cube_bbox,
            corners_2d=obs.corners_2d,
        )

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
            hsegs = np.empty((0, 4), dtype=np.int32)
            hbuck = np.array([], dtype=np.int32)
        else:
            hsegs = lines.reshape(-1, 4)
            hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs],
                             dtype=np.int32)

        # Module C: Pose (颜色感知 + 帧间位姿传递)
        gap = frame_id - self._prev_solved_id if self._prev_solved_id is not None else 999
        _r0 = self._prev_rvec if gap <= 1 else None
        _t0 = self._prev_tvec if gap <= 1 else None
        sol = solve_pose_color_aware(
            obs.centers_2d, obs.corners_2d,
            hsegs.astype(np.float64) if len(hsegs) > 0 else None,
            hbuck if len(hbuck) > 0 else None,
            obs.cube_bbox,
            obs.image_bgr, self.K,
            mahal_params_path=self.mahal_params_path,
            max_nfev=80,
            rvec0=_r0,
            tvec0=_t0,
            cube_mask=obs.cube_mask,
        )
        if sol['rvec'] is None:
            self._prev_rvec = None
            self._prev_tvec = None
            self._prev_solved_id = None
            return None

        obs.rvec = sol['rvec']
        obs.tvec = sol['tvec']
        obs.axis = sol.get('axis', 'z')
        obs.theta1_deg = sol['theta1_deg']
        obs.theta2_deg = sol['theta2_deg']
        obs.unreliable_layers = compute_unreliable_layers(
            obs.axis, obs.rvec, obs.tvec, self.K,
            obs.corners_2d,
        )

        self._prev_rvec = sol['rvec'].copy()
        self._prev_tvec = sol['tvec'].copy()
        self._prev_solved_id = frame_id

        # Module D: Color extraction
        self.synthesizer.process(obs)

        return obs
