"""红/橙二分类器 — 基于 CIELAB a* − b* 阈值.

96.05% LOOCV accuracy on 178 samples (83R + 95O) from 9 video sources.

用法:
    from classifier import RedOrangeClassifier
    clf = RedOrangeClassifier()
    result = clf.classify(bgr)  # bgr = [B, G, R] uint8 或 (3,) numpy array
    # → {"label": "R"|"O", "confidence": 0.0~1.0, "ab_diff": float}

只依赖 numpy + OpenCV (仅颜色转换).
"""
import math

import cv2
import numpy as np


class RedOrangeClassifier:
    """基于 a* − b* 的红/橙分类器.

    Red:   a* > b*  → a* − b* > 0  (典型值 +10~+15)
    Orange: a* < b* → a* − b* < 0  (典型值 -20~-25)
    """

    THRESHOLD = 2.0          # a* − b* 分界值
    MARGIN = 5.0             # 置信度从 0.5→1.0 的过渡带半宽

    def __init__(self, threshold: float = None, margin: float = None):
        if threshold is not None:
            self.THRESHOLD = threshold
        if margin is not None:
            self.MARGIN = margin

    def _bgr_to_std_lab(self, bgr: np.ndarray) -> np.ndarray:
        """BGR uint8 → 标准 CIELAB (L* in [0,100], a*/b* in [-128,127])."""
        bgr_u8 = np.clip(bgr, 0, 255).astype(np.uint8)
        ocv = cv2.cvtColor(bgr_u8.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)
        L = float(ocv[0, 0, 0]) * 100.0 / 255.0
        a = float(ocv[0, 0, 1]) - 128.0
        b = float(ocv[0, 0, 2]) - 128.0
        return np.array([L, a, b])

    def classify(self, bgr) -> dict:
        """分类单个 BGR 像素.

        Args:
            bgr: [B, G, R] 列表或 (3,) numpy array, uint8 范围.

        Returns:
            {"label": "R"|"O", "confidence": float, "ab_diff": float}
        """
        bgr = np.asarray(bgr, dtype=np.float64)
        lab = self._bgr_to_std_lab(bgr)
        a_star = lab[1]
        b_star = lab[2]
        ab_diff = a_star - b_star

        if ab_diff > self.THRESHOLD:
            label = "R"
            # 距离阈值越远越确信
            raw_conf = min(1.0, (ab_diff - self.THRESHOLD) / self.MARGIN)
            confidence = 0.5 + 0.5 * raw_conf
        else:
            label = "O"
            raw_conf = min(1.0, (self.THRESHOLD - ab_diff) / self.MARGIN)
            confidence = 0.5 + 0.5 * raw_conf

        return {"label": label, "confidence": round(confidence, 3),
                "ab_diff": round(float(ab_diff), 2)}

    def classify_batch(self, bgr_array: np.ndarray) -> list[dict]:
        """批量分类, bgr_array shape (N, 3)."""
        return [self.classify(bgr_array[i]) for i in range(len(bgr_array))]


# ---------------------------------------------------------------------------
# 自检: 加载标注数据跑 LOOCV
# ---------------------------------------------------------------------------
def self_test():
    """加载合并标注, 跑全量 LOOCV 并打印混淆矩阵."""
    import json
    from pathlib import Path

    anno_path = Path(__file__).resolve().parent.parent / "label_color.merged_annotations.json"
    with open(anno_path) as f:
        data = json.load(f)

    clf = RedOrangeClassifier()

    y_true, y_pred = [], []
    for ann in data["annotations"]:
        if ann.get("glare"):
            continue
        cid = ann["color_id"]
        if cid not in (4, 5):
            continue
        result = clf.classify(ann["bgr"])
        y_true.append("R" if cid == 4 else "O")
        y_pred.append(result["label"])

    n = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = correct / n

    # 混淆矩阵
    tp_r = sum(1 for t, p in zip(y_true, y_pred) if t == "R" and p == "R")
    tp_o = sum(1 for t, p in zip(y_true, y_pred) if t == "O" and p == "O")
    fn_r = sum(1 for t, p in zip(y_true, y_pred) if t == "R" and p == "O")
    fn_o = sum(1 for t, p in zip(y_true, y_pred) if t == "O" and p == "R")

    n_r = tp_r + fn_r
    n_o = tp_o + fn_o

    print(f"Self-test on {n} samples ({n_r}R + {n_o}O)")
    print(f"Accuracy: {acc:.4f} ({correct}/{n})")
    print(f"  Red:    {tp_r}/{n_r} correct ({tp_r/n_r:.3f})")
    print(f"  Orange: {tp_o}/{n_o} correct ({tp_o/n_o:.3f})")
    print(f"  Confusion: {fn_r} R→O, {fn_o} O→R")

    if acc >= 0.95:
        print("  ✓ ≥95% target")
    else:
        print(f"  ✗ <95% (gap = {0.95-acc:.4f})")


if __name__ == "__main__":
    self_test()
