"""第二轮研究: 降低 Orange 误判率.

分析 6 个被误判的 Orange 样本, 探索:
1. 它们是否来自特定视频 (光照偏差)?
2. 加入第二维特征能否纠正?
3. 二维 LDA / 线性 SVM 的 LOOCV 准确率.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

ANNOTATIONS_PATH = Path(__file__).resolve().parent.parent / "label_color.merged_annotations.json"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def load_data():
    with open(ANNOTATIONS_PATH) as f:
        data = json.load(f)

    samples = []  # [{bgr, lab, color_id, color_name, video}]
    for ann in data["annotations"]:
        if ann.get("glare"):
            continue
        cid = ann["color_id"]
        if cid not in (4, 5):
            continue
        bgr = np.array(ann["bgr"], dtype=np.float64)
        ocv_lab = np.array(ann["lab"], dtype=np.float64)
        # 标准 CIELAB
        L_std = ocv_lab[0] * 100.0 / 255.0
        a_std = ocv_lab[1] - 128.0
        b_std = ocv_lab[2] - 128.0
        C = math.sqrt(a_std * a_std + b_std * b_std)
        h = math.degrees(math.atan2(b_std, a_std))
        if h < 0:
            h += 360.0

        samples.append({
            "bgr": bgr,
            "L": L_std, "a": a_std, "b": b_std,
            "C": C, "h": h,
            "ab_diff": a_std - b_std,
            "ab_ratio": a_std / (b_std + 1e-6),
            "color_id": cid,
            "label": "R" if cid == 4 else "O",
            "video": ann.get("video", "?"),
        })
    return samples


def analyze_misclassifications(samples: list, threshold: float = 2.0):
    """分析 a*−b* 阈值 2.0 下的误判样本."""
    errors = []
    for s in samples:
        pred = "R" if s["ab_diff"] > threshold else "O"
        if pred != s["label"]:
            errors.append({**s, "pred": pred})

    print(f"\n{'='*60}")
    print(f"a*−b* 阈值={threshold} 下的误判 ({len(errors)}/{len(samples)})")
    print(f"{'='*60}")

    # 按来源视频分组
    from collections import Counter
    video_counts = Counter(e["video"] for e in errors)
    total_by_video = Counter(s["video"] for s in samples)
    print("\n误判按视频分布:")
    for v, n in video_counts.most_common():
        print(f"  {v[:50]:50s}  {n}/{total_by_video[v]}")

    # 逐条打印误判样本的特征
    print(f"\n{'='*60}")
    print("逐条误判详情 (O→R 误判):")
    o_errors = [e for e in errors if e["label"] == "O"]
    for i, e in enumerate(o_errors):
        print(f"\n  [{i+1}] video: {e['video'][:60]}")
        print(f"      L*={e['L']:.1f}  a*={e['a']:.1f}  b*={e['b']:.1f}")
        print(f"      C*={e['C']:.1f}  h°={e['h']:.1f}")
        print(f"      a*−b*={e['ab_diff']:.1f}  (threshold={threshold}, 应<{threshold}判O)")
        print(f"      bgr={[int(x) for x in e['bgr']]}")

    print(f"\n逐条误判详情 (R→O 误判):")
    r_errors = [e for e in errors if e["label"] == "R"]
    for i, e in enumerate(r_errors):
        print(f"\n  [{i+1}] video: {e['video'][:60]}")
        print(f"      L*={e['L']:.1f}  a*={e['a']:.1f}  b*={e['b']:.1f}")
        print(f"      C*={e['C']:.1f}  h°={e['h']:.1f}")
        print(f"      a*−b*={e['ab_diff']:.1f}  (threshold={threshold}, 应>{threshold}判R)")
        print(f"      bgr={[int(x) for x in e['bgr']]}")

    return errors


def loocv_2d(samples: list, feats_r: np.ndarray, feats_o: np.ndarray, name: str):
    """二维特征 LOOCV: 线性 SVM 风格 (到两类中心的最小 Mahalanobis 距离)."""
    n_r, n_o = len(feats_r), len(feats_o)
    all_feats = np.concatenate([feats_r, feats_o])
    labels = np.array([0] * n_r + [1] * n_o)

    correct = 0
    r_correct, o_correct = 0, 0
    r_confusion, o_confusion = 0, 0

    for i in range(len(all_feats)):
        test = all_feats[i]
        train = np.delete(all_feats, i, axis=0)
        train_labels = np.delete(labels, i)

        mask_r = train_labels == 0
        mask_o = train_labels == 1

        mu_r = np.mean(train[mask_r], axis=0)
        mu_o = np.mean(train[mask_o], axis=0)

        # 用 pooled covariance 的 LDA 方向
        cov_r = np.cov(train[mask_r], rowvar=False) + np.eye(feats_r.shape[1]) * 1e-4
        cov_o = np.cov(train[mask_o], rowvar=False) + np.eye(feats_r.shape[1]) * 1e-4

        inv_r = np.linalg.inv(cov_r)
        inv_o = np.linalg.inv(cov_o)

        d_r = math.sqrt(float((test - mu_r) @ inv_r @ (test - mu_r)))
        d_o = math.sqrt(float((test - mu_o) @ inv_o @ (test - mu_o)))

        pred = 0 if d_r <= d_o else 1
        true = labels[i]
        if pred == true:
            correct += 1
            if true == 0:
                r_correct += 1
            else:
                o_correct += 1
        else:
            if true == 0:
                r_confusion += 1
            else:
                o_confusion += 1

    acc = correct / len(all_feats)
    return {
        "name": name,
        "accuracy": round(acc, 4),
        "r_accuracy": round(r_correct / n_r, 4) if n_r else 0,
        "o_accuracy": round(o_correct / n_o, 4) if n_o else 0,
        "r_confusion": r_confusion,
        "o_confusion": o_confusion,
    }


def evaluate_feature_pairs(samples: list):
    """测试多维特征组合的 Mahalanobis LOOCV."""
    r_samples = [s for s in samples if s["label"] == "R"]
    o_samples = [s for s in samples if s["label"] == "O"]

    print(f"\n{'='*60}")
    print("二维特征组合 Mahalanobis LOOCV")
    print(f"{'='*60}")

    combos = [
        ("ab_diff + L*", ["ab_diff", "L"]),
        ("ab_diff + C*", ["ab_diff", "C"]),
        ("h° + C*", ["h", "C"]),
        ("a* + b*", ["a", "b"]),
        ("ab_diff + h°", ["ab_diff", "h"]),
        ("a* + L*", ["a", "L"]),
        ("L* + h°", ["L", "h"]),
        ("LCh 3D", ["L", "C", "h"]),
        ("Lab 3D", ["L", "a", "b"]),
    ]

    results = []
    baseline_1d = loocv_2d(
        samples,
        np.array([[s["ab_diff"]] for s in r_samples]),
        np.array([[s["ab_diff"]] for s in o_samples]),
        "ab_diff (baseline)"
    )
    print(f"\n  {'ab_diff (baseline)':25s}  acc={baseline_1d['accuracy']:.4f}  "
          f"R={baseline_1d['r_accuracy']:.4f}  O={baseline_1d['o_accuracy']:.4f}  "
          f"err: R→O={baseline_1d['r_confusion']} O→R={baseline_1d['o_confusion']}")
    results.append(baseline_1d)

    for name, keys in combos:
        feat_r = np.array([[s[k] for k in keys] for s in r_samples])
        feat_o = np.array([[s[k] for k in keys] for s in o_samples])
        r = loocv_2d(samples, feat_r, feat_o, name)
        print(f"  {name:25s}  acc={r['accuracy']:.4f}  "
              f"R={r['r_accuracy']:.4f}  O={r['o_accuracy']:.4f}  "
              f"err: R→O={r['r_confusion']} O→R={r['o_confusion']}")
        results.append(r)

    best = max(results, key=lambda x: x["accuracy"])
    print(f"\n  BEST: {best['name']}  acc={best['accuracy']}")
    return results


def loocv_lda(samples: list):
    """Fisher LDA 投影方向的 LOOCV."""
    r_samples = [s for s in samples if s["label"] == "R"]
    o_samples = [s for s in samples if s["label"] == "O"]

    # 尝试多种二维/三维特征
    feature_sets = [
        ("ab_diff + L*", ["ab_diff", "L"]),
        ("ab_diff + C*", ["ab_diff", "C"]),
        ("h° + C*", ["h", "C"]),
        ("a* + b*", ["a", "b"]),
        ("LCh all", ["L", "C", "h"]),
        ("Lab all", ["L", "a", "b"]),
    ]

    print(f"\n{'='*60}")
    print("Fisher LDA LOOCV (线性投影后一维阈值)")
    print(f"{'='*60}")

    for name, keys in feature_sets:
        feat_r = np.array([[s[k] for k in keys] for s in r_samples])
        feat_o = np.array([[s[k] for k in keys] for s in o_samples])

        n_r, n_o = len(feat_r), len(feat_o)
        all_feats = np.concatenate([feat_r, feat_o])
        labels = np.array([0] * n_r + [1] * n_o)

        correct = 0
        r_correct, o_correct = 0, 0

        for i in range(len(all_feats)):
            test = all_feats[i]
            train = np.delete(all_feats, i, axis=0)
            train_labels = np.delete(labels, i)

            mask_r = train_labels == 0
            mask_o = train_labels == 1

            mu_r = np.mean(train[mask_r], axis=0)
            mu_o = np.mean(train[mask_o], axis=0)
            cov_r = np.cov(train[mask_r], rowvar=False)
            cov_o = np.cov(train[mask_o], rowvar=False)
            Sw = cov_r + cov_o + np.eye(feat_r.shape[1]) * 1e-4

            # Fisher LDA 方向
            try:
                w = np.linalg.inv(Sw) @ (mu_r - mu_o)
            except np.linalg.LinAlgError:
                w = mu_r - mu_o

            # 投影
            proj_r = train[mask_r] @ w
            proj_o = train[mask_o] @ w
            test_proj = float(test @ w)

            # 在投影方向上用中心中点作为阈值
            mid = (np.mean(proj_r) + np.mean(proj_o)) / 2.0

            if (np.mean(proj_r) > np.mean(proj_o)):
                pred = 0 if test_proj > mid else 1
            else:
                pred = 0 if test_proj < mid else 1

            true = labels[i]
            if pred == true:
                correct += 1
                if true == 0:
                    r_correct += 1
                else:
                    o_correct += 1

        acc = correct / len(all_feats)
        print(f"  {name:25s}  acc={acc:.4f}  "
              f"R={r_correct/n_r:.4f}  O={o_correct/n_o:.4f}  "
              f"w={[round(float(x), 2) for x in w]}")


def main():
    print("=" * 60)
    print("Round 2: Reducing Orange Misclassification")
    print("=" * 60)

    samples = load_data()
    print(f"\nLoaded: {len(samples)} samples "
          f"({sum(1 for s in samples if s['label']=='R')}R + "
          f"{sum(1 for s in samples if s['label']=='O')}O)")

    # 1. 分析当前误判
    errors = analyze_misclassifications(samples, threshold=2.0)

    # 2. 调优阈值: 扫描阈值看 R/O tradeoff
    print(f"\n{'='*60}")
    print("阈值扫描 (a*−b* 一维)")
    print(f"{'='*60}")
    best_t, best_acc, best_o = 0, 0, 0
    r_list = [s for s in samples if s["label"] == "R"]
    o_list = [s for s in samples if s["label"] == "O"]
    for t in np.arange(-10, 20, 0.5):
        r_ok = sum(1 for s in r_list if s["ab_diff"] > t)
        o_ok = sum(1 for s in o_list if s["ab_diff"] < t)
        acc = (r_ok + o_ok) / len(samples)
        if o_ok / len(o_list) > 0.95 and acc > best_acc:
            best_t, best_acc, best_o = t, acc, o_ok / len(o_list)
    print(f"  Best threshold with O>95%: {best_t:.1f}  "
          f"acc={best_acc:.4f}  O_acc={best_o:.4f}")

    # 全量扫描输出
    print(f"\n  {'thresh':>7s}  {'acc':>7s}  {'R_acc':>7s}  {'O_acc':>7s}  {'R→O':>5s}  {'O→R':>5s}")
    for t in np.arange(-10, 20, 0.5):
        r_ok = sum(1 for s in r_list if s["ab_diff"] > t)
        o_ok = sum(1 for s in o_list if s["ab_diff"] < t)
        acc = (r_ok + o_ok) / len(samples)
        if acc > 0.94:
            print(f"  {t:7.1f}  {acc:7.4f}  {r_ok/len(r_list):7.4f}  {o_ok/len(o_list):7.4f}  "
                  f"{len(r_list)-r_ok:5d}  {len(o_list)-o_ok:5d}")

    # 3. 二维特征 Mahalanobis LOOCV
    evaluate_feature_pairs(samples)

    # 4. Fisher LDA
    loocv_lda(samples)


if __name__ == "__main__":
    main()
