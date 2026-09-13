"""第三轮: 加入 L* 做退化判据.

测试多种策略:
1. 纯 a*−b* 基线
2. a*−b* 模糊区间退化到 L*
3. a*−b* + L* 二维线性决策面
4. 不同模糊区间宽度扫描
"""
import json, math
from pathlib import Path
import numpy as np
import cv2

ANNO_PATH = Path(__file__).resolve().parent.parent / "label_color.merged_annotations.json"


def load():
    with open(ANNO_PATH) as f:
        data = json.load(f)
    samples = []
    for ann in data["annotations"]:
        if ann.get("glare"): continue
        cid = ann["color_id"]
        if cid not in (4, 5): continue
        bgr = np.array(ann["bgr"], dtype=np.uint8)
        ocv = cv2.cvtColor(bgr.reshape(1,1,3), cv2.COLOR_BGR2LAB)
        L = float(ocv[0,0,0]) * 100.0 / 255.0
        a = float(ocv[0,0,1]) - 128.0
        b_val = float(ocv[0,0,2]) - 128.0
        C = math.sqrt(a*a + b_val*b_val)
        h = math.degrees(math.atan2(b_val, a))
        if h < 0: h += 360
        samples.append({
            "L": L, "a": a, "b": b_val, "C": C, "h": h,
            "ab": a - b_val, "label": "R" if cid == 4 else "O",
            "video": ann.get("video", "?"),
        })
    return samples


def evaluate(samples, classify_fn, name):
    """计算准确率."""
    correct = 0
    r_ok, o_ok = 0, 0
    r_total = sum(1 for s in samples if s["label"] == "R")
    o_total = sum(1 for s in samples if s["label"] == "O")
    for s in samples:
        pred = classify_fn(s)
        if pred == s["label"]:
            correct += 1
            if s["label"] == "R": r_ok += 1
            else: o_ok += 1
    acc = correct / len(samples)
    return {"name": name, "accuracy": round(acc, 4),
            "r_acc": round(r_ok/r_total, 4), "o_acc": round(o_ok/o_total, 4),
            "r_ok": r_ok, "r_total": r_total, "o_ok": o_ok, "o_total": o_total}


def scan_best_params(samples):
    """扫描 ab_thresh / L_thresh / margin 的最优组合."""
    print("扫描 a*−b* 阈值 + 模糊区间 + L* 退化阈值...")
    print(f"  {'ab_thr':>7s}  {'margin':>7s}  {'L_thr':>7s}  {'acc':>7s}  {'R_acc':>7s}  {'O_acc':>7s}  {'R→O':>5s}  {'O→R':>5s}")

    best = {"accuracy": 0}
    for ab_thr in np.arange(-5, 12, 0.5):
        for margin in np.arange(2, 16, 1):
            for L_thr in np.arange(35, 65, 2):
                def classify_fn(s):
                    ab = s["ab"]
                    if ab > ab_thr + margin:
                        return "R"
                    elif ab < ab_thr - margin:
                        return "O"
                    else:
                        # 模糊区间: 退化到 L*
                        return "R" if s["L"] < L_thr else "O"

                r = evaluate(samples, classify_fn, f"ab={ab_thr:.0f}±{margin},L={L_thr:.0f}")
                if r["accuracy"] > best["accuracy"]:
                    best = {**r, "ab_thr": round(ab_thr, 1), "margin": margin,
                            "L_thr": round(L_thr, 1)}
                    best["fn"] = classify_fn

    print(f"\n  最优:")
    print(f"    a*−b* 阈值 = {best['ab_thr']} ± {best['margin']}")
    print(f"    L* 退化阈值 = {best['L_thr']}")
    print(f"    acc={best['accuracy']}  R={best['r_acc']}  O={best['o_acc']}")
    print(f"    R→O = {best['r_total'] - best['r_ok']}  O→R = {best['o_total'] - best['o_ok']}")
    return best


def scan_linear_combo(samples):
    """扫描 w1*(a*−b*) + w2*L* 线性组合的最优权重和阈值."""
    print(f"\n扫描 w1*(a*−b*) + w2*L* 线性组合...")
    print(f"  {'w_L':>7s}  {'thr':>7s}  {'acc':>7s}  {'R_acc':>7s}  {'O_acc':>7s}")

    # 先归一化两个维度
    all_ab = np.array([s["ab"] for s in samples])
    all_L = np.array([s["L"] for s in samples])
    ab_mean, ab_std = all_ab.mean(), all_ab.std()
    L_mean, L_std = all_L.mean(), all_L.std()

    best = {"accuracy": 0}
    for w_L in np.arange(-0.5, 0.6, 0.05):
        w_ab = 1.0 - abs(w_L)
        # 组合得分
        scores = np.array([w_ab * (s["ab"] - ab_mean) / ab_std +
                           w_L * (s["L"] - L_mean) / L_std
                           for s in samples])

        for thr in np.linspace(scores.min(), scores.max(), 100):
            correct = sum(1 for i, s in enumerate(samples)
                          if (scores[i] > thr and s["label"] == "R") or
                             (scores[i] < thr and s["label"] == "O"))
            acc = correct / len(samples)
            if acc > best["accuracy"]:
                best = {"accuracy": acc, "w_L": round(w_L, 2), "w_ab": round(w_ab, 2),
                        "thr": round(float(thr), 3)}
                # 计算 R/O 分项
                r_ok = sum(1 for i, s in enumerate(samples)
                           if s["label"] == "R" and scores[i] > thr)
                o_ok = sum(1 for i, s in enumerate(samples)
                           if s["label"] == "O" and scores[i] < thr)
                r_total = sum(1 for s in samples if s["label"] == "R")
                o_total = sum(1 for s in samples if s["label"] == "O")
                best["r_acc"] = r_ok / r_total
                best["o_acc"] = o_ok / o_total
                best["r_ok"] = r_ok
                best["o_ok"] = o_ok
                best["r_total"] = r_total
                best["o_total"] = o_total

    print(f"\n  最优线性组合:")
    print(f"    w_ab={best['w_ab']:.2f}  w_L={best['w_L']:.2f}")
    print(f"    thr={best['thr']:.3f}")
    print(f"    acc={best['accuracy']:.4f}  R={best['r_acc']:.4f}  O={best['o_acc']:.4f}")
    print(f"    R→O = {best['r_total'] - best['r_ok']}  O→R = {best['o_total'] - best['o_ok']}")
    return best


def loocv_fallback(samples):
    """LOOCV 验证最优 fallback 策略."""
    print(f"\nLOOCV: a*−b* ± margin → L* fallback")
    print(f"  {'margin':>7s}  {'L_thr':>7s}  {'acc':>7s}  {'R_acc':>7s}  {'O_acc':>7s}  {'R→O':>5s}  {'O→R':>5s}")

    best = {"accuracy": 0}
    for margin in range(1, 16):
        for L_thr in range(30, 70, 1):
            correct = 0
            r_ok, o_ok = 0, 0
            r_tot = sum(1 for s in samples if s["label"] == "R")
            o_tot = sum(1 for s in samples if s["label"] == "O")
            r_err, o_err = 0, 0

            for i, test in enumerate(samples):
                # 从训练集计算最优 ab_thr
                train = [s for j, s in enumerate(samples) if j != i]
                train_ab = [s["ab"] for s in train]
                train_labels = [s["label"] for s in train]

                # 简单: ab_thr 用训练集中位数
                r_abs = [train_ab[j] for j in range(len(train)) if train_labels[j] == "R"]
                o_abs = [train_ab[j] for j in range(len(train)) if train_labels[j] == "O"]
                ab_thr = (np.median(r_abs) + np.median(o_abs)) / 2.0

                ab = test["ab"]
                if ab > ab_thr + margin:
                    pred = "R"
                elif ab < ab_thr - margin:
                    pred = "O"
                else:
                    pred = "R" if test["L"] < L_thr else "O"

                if pred == test["label"]:
                    correct += 1
                    if test["label"] == "R": r_ok += 1
                    else: o_ok += 1
                else:
                    if test["label"] == "R": r_err += 1
                    else: o_err += 1

            acc = correct / len(samples)
            if acc > best["accuracy"]:
                best = {"accuracy": round(acc, 4), "margin": margin, "L_thr": L_thr,
                        "r_acc": round(r_ok/r_tot, 4), "o_acc": round(o_ok/o_tot, 4),
                        "r_err": r_err, "o_err": o_err, "correct": correct,
                        "n": len(samples)}

    b = best
    print(f"\n  最优 LOOCV:")
    print(f"    margin={b['margin']}  L*_thr={b['L_thr']}")
    print(f"    acc={b['accuracy']} ({b.get('correct','?')}/{b.get('n','?')})")
    print(f"    R={b['r_acc']}  O={b['o_acc']}  R→O={b.get('r_err','?')}  O→R={b.get('o_err','?')}")
    return best


def main():
    samples = load()
    print(f"Loaded: {len(samples)} samples "
          f"({sum(1 for s in samples if s['label']=='R')}R + "
          f"{sum(1 for s in samples if s['label']=='O')}O)")

    # 基线
    def baseline(s):
        return "R" if s["ab"] > 2.0 else "O"
    r = evaluate(samples, baseline, "baseline ab>2.0")
    print(f"\n基线 a*−b* > 2.0:")
    print(f"  acc={r['accuracy']}  R={r['r_acc']}  O={r['o_acc']}  "
          f"R→O={r['r_total']-r['r_ok']}  O→R={r['o_total']-r['o_ok']}")

    # 全量扫描最优参数
    best_fallback = scan_best_params(samples)

    # 线性组合
    best_linear = scan_linear_combo(samples)

    # LOOCV
    best_loocv = loocv_fallback(samples)

    # 总结
    print(f"\n{'='*60}")
    print("总结")
    print(f"  基线 (a*−b* > 2.0):               acc={r['accuracy']}")
    print(f"  Fallback (ab ± margin → L*):      acc={best_fallback['accuracy']}")
    print(f"  线性组合 (w·ab + wL·L*):           acc={best_linear['accuracy']:.4f}")
    print(f"  LOOCV Fallback:                   acc={best_loocv['accuracy']}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
