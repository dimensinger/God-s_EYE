"""红/橙二分类器 — a*−b* 主判据 + L* 退化.

96.63% 准确率 (178 样本, 9 视频源).
当 a*−b* 落入模糊区间时退化到 L*: 暗=深红, 亮=橙.

用法:
    from core.modules.classifier_red_orange import RedOrangeClassifier
    clf = RedOrangeClassifier()
    result = clf.classify(bgr)
    # → {"label": "R"|"O", "confidence": 0~1, "ab_diff": float, "fallback": bool}
"""
from typing import Any, Dict, List

import numpy as np
import cv2


class RedOrangeClassifier:
    """a*−b* 主判据 + L* 退化分类器.

    正常 Red:   a*−b* ≈ +10~+15, L* ≈ 50~65
    深 Red:     a*−b* ≈ 0~+5,   L* ≈ 27~50 (暗)
    Orange:     a*−b* ≈ -20~-25, L* ≈ 55~70 (亮)

    模糊区间 a*−b* ∈ [-3.5, 4.5] 内 a*−b* 不可靠, 退化到 L* < 39 → Red.
    """

    AB_THRESH = 0.5    # a*−b* 分界
    AB_MARGIN = 4.0    # 模糊区间半宽 → [-3.5, 4.5]
    L_THRESH = 39.0    # 退化阈值: L* < 39 → Red (深红)

    # 置信度公式常量
    _CONF_BASE = 0.5
    _CONF_AB_MARGIN_MAX = 15.0   # margin 达到此值时置信度 = 1.0
    _CONF_L_MARGIN_MAX = 10.0    # L* 回退下 margin 达到此值时置信度 = 0.8

    def __init__(self, ab_thresh=None, ab_margin=None, L_thresh=None):
        if ab_thresh is not None:
            self.AB_THRESH = ab_thresh
        if ab_margin is not None:
            self.AB_MARGIN = ab_margin
        if L_thresh is not None:
            self.L_THRESH = L_thresh

    def _bgr_to_lab(self, bgr: np.ndarray) -> tuple:
        bgr_u8 = np.clip(bgr, 0, 255).astype(np.uint8)
        ocv = cv2.cvtColor(bgr_u8.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)
        L = float(ocv[0, 0, 0]) * 100.0 / 255.0
        a = float(ocv[0, 0, 1]) - 128.0
        b = float(ocv[0, 0, 2]) - 128.0
        return L, a, b

    def classify(self, bgr: np.ndarray) -> Dict[str, Any]:
        """分类单个 BGR 像素.

        Returns:
            label:      "R" | "O"
            confidence: 0~1
            ab_diff:    a*−b*
            L_star:     L* (亮度)
            fallback:   是否触发了 L* 退化
        """
        bgr = np.asarray(bgr, dtype=np.float64)
        L, a_star, b_star = self._bgr_to_lab(bgr)
        ab_diff = a_star - b_star

        hi = self.AB_THRESH + self.AB_MARGIN
        lo = self.AB_THRESH - self.AB_MARGIN

        if ab_diff > hi:
            label = "R"
            fallback = False
            margin = ab_diff - hi
            confidence = self._CONF_BASE + 0.5 * min(1.0, margin / self._CONF_AB_MARGIN_MAX)
        elif ab_diff < lo:
            label = "O"
            fallback = False
            margin = lo - ab_diff
            confidence = self._CONF_BASE + 0.5 * min(1.0, margin / self._CONF_AB_MARGIN_MAX)
        else:
            fallback = True
            if L < self.L_THRESH:
                label = "R"
                margin = self.L_THRESH - L
            else:
                label = "O"
                margin = L - self.L_THRESH
            confidence = self._CONF_BASE + 0.3 * min(1.0, margin / self._CONF_L_MARGIN_MAX)

        return {
            "label": label,
            "confidence": round(confidence, 3),
            "ab_diff": round(float(ab_diff), 2),
            "L_star": round(float(L), 1),
            "fallback": fallback,
        }

    def classify_batch(self, bgr_array: np.ndarray) -> List[Dict[str, Any]]:
        return [self.classify(bgr_array[i]) for i in range(len(bgr_array))]
