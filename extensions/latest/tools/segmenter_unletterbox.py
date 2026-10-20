"""Isolated explicit-size adapter; mask coordinates explicitly undo centered letterbox.

Default1280 matches the frozen checkpoint's actual inference size. Only mask padding removal changes; class selection, binary threshold, nearest
interpolation and original display orientation are unchanged.
"""
from numbers import Integral
from typing import List, Optional
import cv2
import numpy as np
from mask_coordinates import unletterbox_binary
from core.pipeline.observation import FrameObservation
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter as OriginalYOLOCubeSegmenter

class YOLOCubeSegmenter(OriginalYOLOCubeSegmenter):
    def __init__(self, model_path: str, conf_threshold: float = .1,
                 imgsz: int = 1280, device: Optional[str] = None):
        if isinstance(imgsz, bool) or not isinstance(imgsz, Integral) or imgsz <= 0:
            raise ValueError('imgsz must be a positive integer pixel size')
        self.imgsz = int(imgsz)
        self.device = device
        super().__init__(model_path, conf_threshold=conf_threshold,
                         imgsz=self.imgsz, device=device)

    def process_batch(self, observations: List[FrameObservation]) -> None:
        """批量 YOLO-seg 推理, 单次模型调用处理多帧。"""
        images = [obs.image_bgr for obs in observations]
        options = dict(conf=self.conf_threshold, verbose=False, imgsz=self.imgsz)
        if self.device is not None:
            options['device'] = self.device
        results_list = self._model(images, **options)

        for obs, result in zip(observations, results_list):
            if result.masks is None or len(result.masks.data) == 0:
                continue

            conf = result.boxes.conf.cpu().numpy()
            best = int(np.argmax(conf))

            mask_lowres = result.masks.data[best].cpu().numpy().astype(np.uint8)
            H, W = obs.image_bgr.shape[:2]
            mask_full = unletterbox_binary(mask_lowres, (H, W))
            obs.cube_mask = (mask_full * 255).astype(np.uint8)
