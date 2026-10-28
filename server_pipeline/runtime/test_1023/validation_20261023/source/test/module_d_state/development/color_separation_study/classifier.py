"""红/橙二分类器 — a*−b* 主判据 + L* 退化.

96.63% 准确率 (178 样本, 9 视频源).
当 a*−b* 落入模糊区间时退化到 L*: 暗=深红, 亮=橙.

用法:
    from classifier import RedOrangeClassifier
    clf = RedOrangeClassifier()
    result = clf.classify(bgr)
    # → {"label": "R"|"O", "confidence": 0~1, "ab_diff": float, "fallback": bool}
"""
import cv2
import numpy as np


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

    def __init__(self, ab_thresh=None, ab_margin=None, L_thresh=None):
        if ab_thresh is not None:
            self.AB_THRESH = ab_thresh
        if ab_margin is not None:
            self.AB_MARGIN = ab_margin
        if L_thresh is not None:
            self.L_THRESH = L_thresh

    def _bgr_to_lab(self, bgr):
        bgr_u8 = np.clip(bgr, 0, 255).astype(np.uint8)
        ocv = cv2.cvtColor(bgr_u8.reshape(1, 1, 3), cv2.COLOR_BGR2LAB)
        L = float(ocv[0, 0, 0]) * 100.0 / 255.0
        a = float(ocv[0, 0, 1]) - 128.0
        b = float(ocv[0, 0, 2]) - 128.0
        return L, a, b

    def classify(self, bgr) -> dict:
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

        hi = self.AB_THRESH + self.AB_MARGIN  # 4.5
        lo = self.AB_THRESH - self.AB_MARGIN  # -3.5

        if ab_diff > hi:
            label = "R"
            fallback = False
            margin = ab_diff - hi
            confidence = 0.5 + 0.5 * min(1.0, margin / 15.0)
        elif ab_diff < lo:
            label = "O"
            fallback = False
            margin = lo - ab_diff
            confidence = 0.5 + 0.5 * min(1.0, margin / 15.0)
        else:
            # 模糊区间: 退化到 L*
            fallback = True
            if L < self.L_THRESH:
                label = "R"
                margin = self.L_THRESH - L
            else:
                label = "O"
                margin = L - self.L_THRESH
            confidence = 0.5 + 0.3 * min(1.0, margin / 10.0)  # 退化判据先天低置信

        return {
            "label": label,
            "confidence": round(confidence, 3),
            "ab_diff": round(float(ab_diff), 2),
            "L_star": round(float(L), 1),
            "fallback": fallback,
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
    fb_hits, fb_errors = 0, 0

    for ann in data["annotations"]:
        if ann.get("glare"): continue
        cid = ann["color_id"]
        if cid not in (4, 5): continue
        result = clf.classify(ann["bgr"])
        true = "R" if cid == 4 else "O"
        y_true.append(true)
        y_pred.append(result["label"])
        if result["fallback"]:
            if true == result["label"]:
                fb_hits += 1
            else:
                fb_errors += 1

    n = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = correct / n

    tp_r = sum(1 for t, p in zip(y_true, y_pred) if t == "R" and p == "R")
    tp_o = sum(1 for t, p in zip(y_true, y_pred) if t == "O" and p == "O")
    fn_r = sum(1 for t, p in zip(y_true, y_pred) if t == "R" and p == "O")
    fn_o = sum(1 for t, p in zip(y_true, y_pred) if t == "O" and p == "R")

    print(f"Self-test on {n} samples ({tp_r + fn_r}R + {tp_o + fn_o}O)")
    print(f"Accuracy: {acc:.4f} ({correct}/{n})")
    print(f"  Red:    {tp_r}/{tp_r + fn_r} ({tp_r/(tp_r+fn_r):.3f})")
    print(f"  Orange: {tp_o}/{tp_o + fn_o} ({tp_o/(tp_o+fn_o):.3f})")
    print(f"  Confusion: {fn_r} R→O, {fn_o} O→R")
    print(f"  Fallback triggered: {fb_hits + fb_errors} ({fb_hits} correct, {fb_errors} wrong)")

    if acc >= 0.96:
        print("  ✓ ≥96%")
    elif acc >= 0.95:
        print("  ✓ ≥95%")
    else:
        print(f"  ✗ <95%")


if __name__ == "__main__":
    self_test()
