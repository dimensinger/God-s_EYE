"""YOLO 魔方检测模块

基于 Ultralytics YOLO 三类目标检测器实现 BaseDetector 接口。
模型类别约定: 0=cube, 1=center, 2=vertex。center/vertex 以小尺寸 bbox
形式返回,本模块对其取 bbox 中心作为关键点坐标填入 FrameObservation。
"""

from typing import Any, Optional

import numpy as np
from ultralytics import YOLO

from ..interfaces import BaseDetector
from ..types import FrameObservation


class YOLODetector(BaseDetector):
    """YOLO 几何检测器实现

    加载已训练的 YOLO 三类检测权重 (cube / center / vertex),
    将每张图的检测结果按类别拆分,填入 FrameObservation:
        - cls=0 (cube)   -> cube_bbox (取最高置信度的一个)
        - cls=1 (center) -> centers_2d (N, 2)
        - cls=2 (vertex) -> corners_2d (M, 2)
    """

    CLASS_CUBE: int = 0
    CLASS_CENTER: int = 1
    CLASS_VERTEX: int = 2

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        device: Optional[str] = None,
    ) -> None:
        """初始化检测器。

        Args:
            model_path: YOLO 权重文件路径 (.pt 或 .onnx)。
            conf_threshold: 置信度阈值,低于此值的检测结果将被过滤。
            imgsz: 推理输入分辨率, 默认 640 (实测 960/1280 不改善召回)。
            device: 推理设备字符串 (例如 "mps", "cuda:0", "cpu"); None 由 ultralytics 自动选择。
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = device
        self._model = YOLO(model_path)

    def process(self, obs: FrameObservation, raw_labels: Any = None) -> None:
        """对 obs.image_bgr 执行 YOLO 推理,按类别拆分填充观测数据总线。

        Args:
            obs: 当前帧观测数据总线; 读取 image_bgr, 写入 cube_bbox/centers_2d/corners_2d。
            raw_labels: 兼容 ABC 签名保留;若不为 None, 则跳过模型推理,
                直接以传入对象 (Ultralytics Results) 作为解析源,便于离线测试或缓存复用。

        Returns:
            None: 通过副作用写入 obs.cube_bbox, obs.centers_2d, obs.corners_2d。
        """
        if raw_labels is None:
            results = self._model.predict(
                obs.image_bgr,
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
            result = results[0]
        else:
            result = raw_labels

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return

        xyxy = boxes.xyxy.cpu().numpy()
        xywh = boxes.xywh.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()

        # --- cube bbox: 取置信度最高的一个 ---
        cube_idx = np.where(cls == self.CLASS_CUBE)[0]
        if cube_idx.size > 0:
            best = cube_idx[np.argmax(conf[cube_idx])]
            x1, y1, x2, y2 = xyxy[best]
        else:
            return

        # --- center 关键点: 取 bbox 中心 ---
        center_idx = np.where(cls == self.CLASS_CENTER)[0]
        if center_idx.size > 0:
            obs.centers_2d = xywh[center_idx, :2].astype(np.float32)

        # --- vertex 关键点: 取 bbox 中心 ---
        vertex_idx = np.where(cls == self.CLASS_VERTEX)[0]
        if vertex_idx.size > 0:
            obs.corners_2d = xywh[vertex_idx, :2].astype(np.float32)

        # --- 用关键点扩展 bbox (YOLO cube bbox 可能偏小, 关键点更可靠) ---
        all_kps = []
        if obs.centers_2d is not None:
            all_kps.append(obs.centers_2d)
        if obs.corners_2d is not None:
            all_kps.append(obs.corners_2d)
        if all_kps:
            kps = np.vstack(all_kps)
            margin = 20  # 关键点外围留白
            x1_exp = max(0, min(x1, np.min(kps[:, 0]) - margin))
            y1_exp = max(0, min(y1, np.min(kps[:, 1]) - margin))
            x2_exp = min(obs.image_bgr.shape[1], max(x2, np.max(kps[:, 0]) + margin))
            y2_exp = min(obs.image_bgr.shape[0], max(y2, np.max(kps[:, 1]) + margin))
            x1, y1, x2, y2 = x1_exp, y1_exp, x2_exp, y2_exp

        obs.cube_bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
