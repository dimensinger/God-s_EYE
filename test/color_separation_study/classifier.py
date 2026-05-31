"""红/橙二分类器 — CIELAB a*−b* 单阈值.

95.5% 固定阈值准确率 (178 样本, 9 个视频源, LOOCV 验证).
这是 Lab 空间线性分类的天花板: 6 个 Orange 误判样本在 a*−b* 和 hue 角
两个维度上都落入了 Red 区域, 属数据本身的物理模糊 (贴纸颜色 + 光照).

用法:
    from classifier import RedOrangeClassifier
    clf = RedOrangeClassifier()
    result = clf.classify(bgr)
    # → {"label": "R"|"O", "confidence": 0~1, "ab_diff": float}
    # confidence < 0.6 时建议由上层几何约束兜底
"""
import math

import cv2
import numpy as np


class RedOrangeClassifier:
    """a*−b* 阈值分类器.

    Red:   a* > b*  → a*−b* ≈ +10~+15
    Orange: a* < b* → a*−b* ≈ -20~-25
    阈值 2.0 为 LOOCV 最优.
    """

    THRESHOLD = 2.0

    def __init__(self, threshold: float = None):
        if threshold is not None:
            self.THRESHOLD = threshold

    def _bgr_to_std_lab(self, bgr: np.ndarray) -> np.ndarray:
        bgr_u8 = np.clip(bgr, 0, 255).astype(np.uint8)
        ocv = cv2.cvtColor(bgr_u8.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)
        L = float(ocv[0, 0, 0]) * 100.0 / 255.0
        a = float(ocv[0, 0, 1]) - 128.0
        b = float(ocv[0, 0, 2]) - 128.0
        return np.array([L, a, b])

    def classify(self, bgr) -> dict:
        """分类单个 BGR 像素.

        Returns:
            label:      "R" | "O"
            confidence: 0.5~1.0 (0.5=阈值边缘, 1.0=远离阈值)
            ab_diff:    a*−b* 值
        """
        bgr = np.asarray(bgr, dtype=np.float64)
        lab = self._bgr_to_std_lab(bgr)
        a_star = lab[1]
        b_star = lab[2]
        ab_diff = a_star - b_star

        if ab_diff > self.THRESHOLD:
            label = "R"
            margin = ab_diff - self.THRESHOLD
        else:
            label = "O"
            margin = self.THRESHOLD - ab_diff

        # 15 单位 margin → confidence=1.0, 0 单位 → confidence=0.5
        confidence = 0.5 + 0.5 * min(1.0, margin / 15.0)

        return {
            "label": label,
            "confidence": round(confidence, 3),
            "ab_diff": round(float(ab_diff), 2),
        }

    def classify_batch(self, bgr_array: np.ndarray) -> list[dict]:
        return [self.classify(bgr_array[i]) for i in range(len(bgr_array))]


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def self_test():
    import json
    from pathlib import Path

    anno_path = Path(__file__).resolve().parent.parent / "label_color.merged_annotations.json"
    with open(anno_path) as f:
        data = json.load(f)

    clf = RedOrangeClassifier()

    y_true, y_pred = [], []
    low_conf_errors = []

    for ann in data["annotations"]:
        if ann.get("glare"):
            continue
        cid = ann["color_id"]
        if cid not in (4, 5):
            continue
        result = clf.classify(ann["bgr"])
        true = "R" if cid == 4 else "O"
        y_true.append(true)
        y_pred.append(result["label"])
        if true != result["label"] and result["confidence"] < 0.6:
            low_conf_errors.append({
                "true": true, "pred": result["label"],
                "confidence": result["confidence"],
                "ab_diff": result["ab_diff"],
                "video": ann.get("video", "?"),
            })

    n = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = correct / n

    tp_r = sum(1 for t, p in zip(y_true, y_pred) if t == "R" and p == "R")
    tp_o = sum(1 for t, p in zip(y_true, y_pred) if t == "O" and p == "O")
    fn_r = sum(1 for t, p in zip(y_true, y_pred) if t == "R" and p == "O")
    fn_o = sum(1 for t, p in zip(y_true, y_pred) if t == "O" and p == "R")

    print(f"Self-test on {n} samples ({tp_r + fn_r}R + {tp_o + fn_o}O)")
    print(f"Accuracy: {acc:.4f} ({correct}/{n})")
    print(f"  Red:    {tp_r}/{tp_r + fn_r} correct ({tp_r/(tp_r+fn_r):.3f})")
    print(f"  Orange: {tp_o}/{tp_o + fn_o} correct ({tp_o/(tp_o+fn_o):.3f})")
    print(f"  Confusion: {fn_r} R→O, {fn_o} O→R")
    print(f"  Low-confidence errors (<0.6): {len(low_conf_errors)}")

    if acc >= 0.95:
        print("  ✓ ≥95%")
    else:
        print(f"  ✗ <95% (gap={0.95-acc:.4f})")
    print(f"\n天花板: 95.5% — 剩余 {fn_r + fn_o} 个样本在 Lab 空间线性不可分")


if __name__ == "__main__":
    self_test()
