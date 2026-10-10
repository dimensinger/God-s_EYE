"""历史YOLO检测器，仅用于旧实验；生产检测器为core.module_a_detection.KeypointDetector。"""
"""YOLO 魔方检测模块

基于 Ultralytics YOLO 三类目标检测器实现 BaseDetector 接口。
模型类别约定: 0=cube, 1=center, 2=vertex。center/vertex 以小尺寸 bbox
形式返回,本模块对其取 bbox 中心作为关键点坐标填入 FrameObservation。
"""

from typing import Any, List, Optional

import numpy as np
from ultralytics import YOLO

from core.pipeline.interfaces import BaseDetector
from core.pipeline.observation import FrameObservation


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
            imgsz: 保留参数, 不再传入模型调用 (与 infer_v4_single.py 保持一致)。
            device: 保留参数, 不再传入模型调用 (与 infer_v4_single.py 保持一致)。
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self._model = YOLO(model_path)

    def process(self, obs: FrameObservation, raw_labels: Any = None) -> None:
        """对 obs.image_bgr 执行 YOLO 推理,按类别拆分填充观测数据总线。"""
        self.process_batch([obs], raw_labels=[raw_labels] if raw_labels is not None else None)

    def process_batch(self, observations: List[FrameObservation],
                      raw_labels: Any = None) -> None:
        """批量 YOLO 推理, 单次模型调用处理多帧。

        Ultralytics 原生支持图像列表输入, 自动利用 GPU batch 并行。
        """
        if raw_labels is not None:
            results_list = raw_labels if isinstance(raw_labels, list) else [raw_labels]
        else:
            images = [obs.image_bgr for obs in observations]
            results_list = self._model(images, conf=self.conf_threshold, verbose=False)

        for obs, result in zip(observations, results_list):
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                continue

            xyxy = boxes.xyxy.cpu().numpy()
            xywh = boxes.xywh.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            conf = boxes.conf.cpu().numpy()

            obs.raw_detections = np.column_stack((xyxy, cls, conf))
            obs.raw_centers_2d = xywh[cls == self.CLASS_CENTER, :2].astype(np.float32)
            obs.raw_corners_2d = xywh[cls == self.CLASS_VERTEX, :2].astype(np.float32)

            cube_idx = np.where(cls == self.CLASS_CUBE)[0]
            if cube_idx.size == 0:
                continue
            best = cube_idx[np.argmax(conf[cube_idx])]
            x1, y1, x2, y2 = xyxy[best]
            obs.cube_confidence = float(conf[best])

            obs.cube_bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))

            center_idx = np.where(cls == self.CLASS_CENTER)[0]
            if center_idx.size > 0:
                obs.centers_2d = self._filter_and_dedup_keypoints(
                    xywh[center_idx, :2].astype(np.float32),
                    conf[center_idx], obs.cube_bbox,
                )

            vertex_idx = np.where(cls == self.CLASS_VERTEX)[0]
            if vertex_idx.size > 0:
                obs.corners_2d = self._filter_and_dedup_keypoints(
                    xywh[vertex_idx, :2].astype(np.float32),
                    conf[vertex_idx], obs.cube_bbox,
                )

    @staticmethod
    def _filter_and_dedup_keypoints(
        points: np.ndarray,
        conf: np.ndarray,
        cube_bbox: tuple[int, int, int, int],
        bbox_margin_ratio: float = 0.10,
        dedup_ratio: float = 0.03,
        min_dist_threshold: float = 6.0,
    ) -> np.ndarray:
        """过滤 bbox 离群点并合并重复关键点，保留高置信检测。"""
        if len(points) == 0:
            return points

        x, y, w, h = cube_bbox
        margin_x = w * bbox_margin_ratio
        margin_y = h * bbox_margin_ratio
        inside = (
            (points[:, 0] >= x - margin_x)
            & (points[:, 0] <= x + w + margin_x)
            & (points[:, 1] >= y - margin_y)
            & (points[:, 1] <= y + h + margin_y)
        )
        points = points[inside]
        conf = np.asarray(conf)[inside]
        if len(points) <= 1:
            return points

        dist_threshold = max(min_dist_threshold, dedup_ratio * min(w, h))
        n = len(points)
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            if not keep[i]:
                continue
            for j in range(i + 1, n):
                if not keep[j]:
                    continue
                if np.linalg.norm(points[i] - points[j]) < dist_threshold:
                    # 保留置信度更高的
                    if conf[i] >= conf[j]:
                        keep[j] = False
                    else:
                        keep[i] = False
                        break  # i 被淘汰, 跳过后续 j
        return points[keep]

    @staticmethod
    def _dedup_corners(
        corners: np.ndarray,
        conf: np.ndarray,
        dist_threshold: float = 5.0,
    ) -> np.ndarray:
        """兼容旧调用：仅合并重复角点。"""
        if len(corners) <= 1:
            return corners
        n = len(corners)
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            if not keep[i]:
                continue
            for j in range(i + 1, n):
                if not keep[j]:
                    continue
                if np.linalg.norm(corners[i] - corners[j]) < dist_threshold:
                    if conf[i] >= conf[j]:
                        keep[j] = False
                    else:
                        keep[i] = False
                        break
        return corners[keep]
