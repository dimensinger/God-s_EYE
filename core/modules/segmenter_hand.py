"""遮挡分割模块

提供两种 BaseHandSegmenter 实现:

* ``YOLOCubeSegmenter`` (v1, 推荐): 使用 YOLO-seg 直接产出魔方实例掩码,
  魔方表面之外 (含手部) 即为遮挡区域。该方案在工程上比单独检测手部更鲁棒。
* ``MediaPipeHandSegmenter`` (占位): 基于 MediaPipe Hands 的手部检测方案,
  尚未实现。当魔方分割模型失效或需要"魔方外"的手部信息时再启用。
"""

from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from ..interfaces import BaseHandSegmenter
from ..types import FrameObservation


class YOLOCubeSegmenter(BaseHandSegmenter):
    """YOLO 实例分割魔方掩码提取器

    将 YOLO-seg 模型输出的 (低分辨率) mask 上采样回原图尺寸,
    填入 obs.cube_mask (255 = 可见魔方表面, 0 = 其他)。

    注意:本类填充的是"魔方"掩码而非"手部"掩码。后续 Module C/D 可通过
    取 cube_bbox 内的反集得到等价的手部遮挡区域。
    """

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        device: Optional[str] = None,
    ) -> None:
        """初始化分割器。

        Args:
            model_path: YOLO-seg 权重路径 (.pt)。
            conf_threshold: 实例置信度阈值。
            imgsz: 推理输入分辨率。
            device: 推理设备字符串; None 由 ultralytics 自动选择。
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = device
        self._model = YOLO(model_path)

    def process(self, obs: FrameObservation) -> None:
        """对 obs.image_bgr 执行 YOLO-seg 推理,填充 obs.cube_mask。

        Args:
            obs: 当前帧观测数据总线; 读取 image_bgr, 写入 cube_mask。

        Returns:
            None: 通过副作用写入 obs.cube_mask。多实例时取置信度最高者。
        """
        result = self._model.predict(
            obs.image_bgr,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]

        if result.masks is None or len(result.masks.data) == 0:
            return

        # 多实例则取置信度最高的一个
        conf = result.boxes.conf.cpu().numpy()
        best = int(np.argmax(conf))

        mask_lowres = result.masks.data[best].cpu().numpy().astype(np.uint8)
        H, W = obs.image_bgr.shape[:2]
        mask_full = cv2.resize(mask_lowres, (W, H), interpolation=cv2.INTER_NEAREST)
        obs.cube_mask = (mask_full * 255).astype(np.uint8)


class MediaPipeHandSegmenter(BaseHandSegmenter):
    """MediaPipe 手部遮罩提取器 (占位实现)

    设计意图: 提取手部 landmarks -> 胖骨架凸包掩码 -> 形态学膨胀。
    适用于需要识别"魔方边缘以外"手部像素的场景。当前 v1 管线由
    ``YOLOCubeSegmenter`` 通过补集隐式覆盖了同一需求,此类暂未实现。
    """

    def __init__(self, dilation_iterations: int = 3) -> None:
        """初始化分割器。

        Args:
            dilation_iterations: 掩码膨胀迭代次数,值越大安全缓冲越大。
        """
        self.dilation_iterations = dilation_iterations

    def process(self, obs: FrameObservation) -> None:
        """提取手部掩码并填充观测数据总线。

        Args:
            obs: 当前帧观测数据总线。

        Returns:
            None: 通过副作用写入 obs.hand_mask。
        """
        # TODO: 实现 MediaPipe 手部检测与掩码生成逻辑
        raise NotImplementedError("MediaPipeHandSegmenter.process 尚未实现")
