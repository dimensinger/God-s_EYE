"""红/橙颜色分离研究 — 多空间定量评估.

从 BGR 出发, 在 Lab / LCh / HSV / 归一化RGB 等空间中评估 Red vs Orange
的分离度, 找出 ≥95% 的分类方案.

用法:
    cd rubiks-cube-perception
    python test/color_separation_study/study_red_orange.py
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 参数 (常量区)
# ---------------------------------------------------------------------------
ANNOTATIONS_PATH = Path(__file__).resolve().parent.parent / "label_color.merged_annotations.json"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
R, O = 4, 5  # color_id

def pyify(obj):
    """递归转换 numpy 标量为 Python 原生类型."""
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: pyify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [pyify(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------
def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """加载 R/O 样本, 返回 (bgr_r, bgr_o, lab_r, lab_o)."""
    with open(ANNOTATIONS_PATH) as f:
        data = json.load(f)

    r_bgr, r_lab = [], []
    o_bgr, o_lab = [], []

    for ann in data["annotations"]:
        if ann.get("glare"):
            continue
        cid = ann["color_id"]
        if cid == R:
            r_bgr.append(ann["bgr"])
            r_lab.append(ann["lab"])
        elif cid == O:
            o_bgr.append(ann["bgr"])
            o_lab.append(ann["lab"])

    return (
        np.array(r_bgr, dtype=np.float64),
        np.array(o_bgr, dtype=np.float64),
        np.array(r_lab, dtype=np.float64),
        np.array(o_lab, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# 颜色空间转换 (全部从 BGR 出发)
# ---------------------------------------------------------------------------
def bgr_to_standard_lab(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 → 标准 CIELAB (L* in [0,100], a*/b* in [-128,127])."""
    # OpenCV 的 Lab 是 L[0,255] a[0,255] b[0,255]
    ocv_lab = cv2.cvtColor(bgr.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB)
    L = ocv_lab[0, 0, 0] * 100.0 / 255.0
    a = ocv_lab[0, 0, 1] - 128.0
    b = ocv_lab[0, 0, 2] - 128.0
    return np.array([L, a, b])


def bgr_to_lch(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 → LCh (L*, C*, h°)."""
    lab = bgr_to_standard_lab(bgr)
    L, a, b = lab
    C = math.sqrt(a * a + b * b)
    h = math.degrees(math.atan2(b, a))  # 0-360, 0=+a (red), 90=+b (yellow)
    if h < 0:
        h += 360.0
    return np.array([L, C, h])


def bgr_to_hsv(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 → HSV (H in [0,360), S/V in [0,1])."""
    hsv = cv2.cvtColor(bgr.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV)
    h = float(hsv[0, 0, 0]) * 2.0  # OpenCV H is [0,180]
    s = float(hsv[0, 0, 1]) / 255.0
    v = float(hsv[0, 0, 2]) / 255.0
    return np.array([h, s, v])


def bgr_to_norm_rgb(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 → 归一化 RGB (r, g). r+g+b=1 所以只取 (r,g)."""
    B, G, R_val = bgr
    total = R_val + G + B
    if total == 0:
        return np.array([0.0, 0.0])
    return np.array([R_val / total, G / total])


def convert_all(bgr_array: np.ndarray) -> dict[str, np.ndarray]:
    """一批 BGR → 所有空间的特征矩阵."""
    features = {
        "ocv_lab": bgr_array.copy(),  # 原样保留 OpenCV Lab 作为参考
        "std_lab": [],
        "lch": [],
        "hsv": [],
        "norm_rgb": [],
        "ab_diff": [],     # a* - b*
        "ab_ratio": [],    # a* / b*
        "hue_only": [],    # LCh h
        "hsv_hue": [],     # HSV H
    }
    for bgr in bgr_array:
        lab = bgr_to_standard_lab(bgr)
        lch = bgr_to_lch(bgr)
        hsv = bgr_to_hsv(bgr)
        nrgb = bgr_to_norm_rgb(bgr)

        features["std_lab"].append(lab)
        features["lch"].append(lch)
        features["hsv"].append(hsv)
        features["norm_rgb"].append(nrgb)
        features["ab_diff"].append(lab[1] - lab[2])   # a* - b*
        features["ab_ratio"].append(lab[1] / (lab[2] + 1e-6))
        features["hue_only"].append(lch[2])            # LCh h
        features["hsv_hue"].append(hsv[0])             # HSV H

    # 标量特征 reshape 为 (n,1)
    scalar_keys = {"ab_diff", "ab_ratio", "hue_only", "hsv_hue"}
    result = {}
    for k, v in features.items():
        arr = np.array(v)
        if k in scalar_keys:
            result[k] = arr[:, np.newaxis]
        else:
            result[k] = arr
    return result


# ---------------------------------------------------------------------------
# 评估指标
# ---------------------------------------------------------------------------
def bhattacharyya_distance(x_r: np.ndarray, x_o: np.ndarray) -> float:
    """Bhattacharyya 距离 (高斯假设, 越大越可分)."""
    mu_r = np.mean(x_r, axis=0)
    mu_o = np.mean(x_o, axis=0)
    cov_r = np.cov(x_r, rowvar=False) + np.eye(x_r.shape[1]) * 1e-6
    cov_o = np.cov(x_o, rowvar=False) + np.eye(x_o.shape[1]) * 1e-6
    cov_avg = (cov_r + cov_o) / 2.0

    try:
        det_avg = np.linalg.det(cov_avg)
        det_r = np.linalg.det(cov_r)
        det_o = np.linalg.det(cov_o)
        term1 = 0.125 * (mu_r - mu_o).T @ np.linalg.inv(cov_avg) @ (mu_r - mu_o)
        term2 = 0.5 * math.log(det_avg / math.sqrt(det_r * det_o))
        return float(term1 + term2)
    except (np.linalg.LinAlgError, ValueError):
        return 0.0


def best_threshold_loocv(values_r: np.ndarray, values_o: np.ndarray) -> dict:
    """一维特征的最优线性阈值 LOOCV 准确率."""
    all_vals = np.concatenate([values_r, values_o])
    labels = np.concatenate([np.zeros(len(values_r)), np.ones(len(values_o))])

    best_acc = 0.0
    best_dir = ""
    best_thresh = 0.0
    best_r_acc = 0.0
    best_o_acc = 0.0

    for direction in ["r > o", "r < o"]:
        for i in range(len(all_vals)):
            thresh = all_vals[i]
            if direction == "r > o":
                pred = (all_vals > thresh).astype(int)
            else:
                pred = (all_vals < thresh).astype(int)

            # leave-one-out: exclude sample i
            loo_pred = np.delete(pred, i)
            loo_label = np.delete(labels, i)
            acc = np.mean(loo_pred == loo_label)

            if acc > best_acc:
                best_acc = acc
                best_dir = direction
                best_thresh = thresh
                best_r_acc = np.mean(loo_pred[loo_label == 0] == 0)
                best_o_acc = np.mean(loo_pred[loo_label == 1] == 1)

    return {
        "accuracy": round(best_acc, 4),
        "threshold": round(float(best_thresh), 4),
        "direction": best_dir,
        "r_accuracy": round(float(best_r_acc), 4),
        "o_accuracy": round(float(best_o_acc), 4),
    }


def evaluate_space(name: str, feats_r: np.ndarray, feats_o: np.ndarray) -> dict:
    """全面评估一个特征空间."""
    result = {"name": name, "dim": feats_r.shape[1]}
    result["bhattacharyya"] = round(bhattacharyya_distance(feats_r, feats_o), 4)

    # 单维度评估
    dim_labels = [f"{name}[{j}]" for j in range(feats_r.shape[1])]
    result["per_dim"] = {}
    for j, label in enumerate(dim_labels):
        result["per_dim"][label] = best_threshold_loocv(feats_r[:, j], feats_o[:, j])

    # 全维度联合 (Mahalanobis 距离分类器 LOOCV)
    if feats_r.shape[1] >= 2:
        result["mahal_loocv"] = mahalanobis_loocv(feats_r, feats_o)
    else:
        # 一维直接用阈值
        result["best_1d"] = result["per_dim"][dim_labels[0]]

    return result


def mahalanobis_loocv(feats_r: np.ndarray, feats_o: np.ndarray) -> dict:
    """Mahalanobis 二分类 LOOCV (到两类中心距离比较)."""
    n_r, n_o = len(feats_r), len(feats_o)
    all_feats = np.concatenate([feats_r, feats_o])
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
        cov_r = np.cov(train[mask_r], rowvar=False) + np.eye(feats_r.shape[1]) * 1e-6
        cov_o = np.cov(train[mask_o], rowvar=False) + np.eye(feats_r.shape[1]) * 1e-6

        inv_r = np.linalg.inv(cov_r)
        inv_o = np.linalg.inv(cov_o)

        diff_r = test - mu_r
        diff_o = test - mu_o
        d_r = math.sqrt(float(diff_r @ inv_r @ diff_r))
        d_o = math.sqrt(float(diff_o @ inv_o @ diff_o))

        pred = 0 if d_r <= d_o else 1
        true = labels[i]
        if pred == true:
            correct += 1
            if true == 0:
                r_correct += 1
            else:
                o_correct += 1

    return {
        "accuracy": round(correct / len(all_feats), 4),
        "r_accuracy": round(r_correct / n_r, 4) if n_r else 0,
        "o_accuracy": round(o_correct / n_o, 4) if n_o else 0,
    }


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------
def plot_1d_histogram(feats_r_all: dict, feats_o_all: dict, dim_name: str, key: str, idx: int):
    """一维直方图: R vs O 在某个维度上的分布."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_r = feats_r_all[key][:, idx]
    x_o = feats_o_all[key][:, idx]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(x_r, bins=40, alpha=0.6, color="red", label=f"Red (n={len(x_r)})")
    ax.hist(x_o, bins=40, alpha=0.6, color="orange", label=f"Orange (n={len(x_o)})")

    # 最优阈值
    res = best_threshold_loocv(x_r, x_o)
    ax.axvline(res["threshold"], color="black", linestyle="--", linewidth=1.5,
               label=f"best thresh={res['threshold']:.2f}, acc={res['accuracy']:.3f}")

    ax.set_xlabel(dim_name)
    ax.set_ylabel("count")
    ax.set_title(f"Red vs Orange — {dim_name}  (Bhattacharyya dist)")
    ax.legend(fontsize=8)
    fig.tight_layout()

    fname = OUTPUT_DIR / f"hist_{dim_name.replace(' ','_').replace('(','').replace(')','').replace('*','')}.png"
    fig.savefig(str(fname), dpi=150)
    plt.close(fig)
    print(f"  saved {fname.name}")


def plot_2d_scatter(feats_r: np.ndarray, feats_o: np.ndarray,
                    xlabel: str, ylabel: str, fname: str):
    """二维散点图."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(feats_r[:, 0], feats_r[:, 1], c="red", s=12, alpha=0.5, label=f"Red (n={len(feats_r)})")
    ax.scatter(feats_o[:, 0], feats_o[:, 1], c="orange", s=12, alpha=0.5, label=f"Orange (n={len(feats_o)})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f"Red vs Orange — {xlabel} vs {ylabel}")
    ax.legend()
    fig.tight_layout()

    path = OUTPUT_DIR / fname
    fig.savefig(str(path), dpi=150)
    plt.close(fig)
    print(f"  saved {path.name}")


def plot_hue_comparison(feats_r_all: dict, feats_o_all: dict):
    """LCh hue vs HSV hue 对比."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # LCh hue
    ax = axes[0]
    h_r_lch = feats_r_all["hue_only"]
    h_o_lch = feats_o_all["hue_only"]
    ax.hist(h_r_lch, bins=40, alpha=0.6, color="red", label=f"Red (n={len(h_r_lch)})")
    ax.hist(h_o_lch, bins=40, alpha=0.6, color="orange", label=f"Orange (n={len(h_o_lch)})")
    res_lch = best_threshold_loocv(h_r_lch, h_o_lch)
    ax.axvline(res_lch["threshold"], color="black", linestyle="--",
               label=f"acc={res_lch['accuracy']:.3f}")
    ax.set_xlabel("LCh hue (degrees)")
    ax.set_ylabel("count")
    ax.set_title("LCh Hue (from CIELAB)")
    ax.legend(fontsize=8)

    # HSV hue
    ax = axes[1]
    h_r_hsv = feats_r_all["hsv_hue"]
    h_o_hsv = feats_o_all["hsv_hue"]
    ax.hist(h_r_hsv, bins=40, alpha=0.6, color="red", label=f"Red (n={len(h_r_hsv)})")
    ax.hist(h_o_hsv, bins=40, alpha=0.6, color="orange", label=f"Orange (n={len(h_o_hsv)})")
    res_hsv = best_threshold_loocv(h_r_hsv, h_o_hsv)
    ax.axvline(res_hsv["threshold"], color="black", linestyle="--",
               label=f"acc={res_hsv['accuracy']:.3f}")
    ax.set_xlabel("HSV hue (degrees)")
    ax.set_ylabel("count")
    ax.set_title("HSV Hue (from RGB)")
    ax.legend(fontsize=8)

    fig.suptitle("Hue Angle: Red vs Orange Separation", fontsize=13)
    fig.tight_layout()
    path = OUTPUT_DIR / "hue_comparison.png"
    fig.savefig(str(path), dpi=150)
    plt.close(fig)
    print(f"  saved {path.name}")


def plot_all_spaces(feats_r_all: dict, feats_o_all: dict):
    """所有空间关键维度对比大图."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    items = [
        ("std_lab", 1, axes[0, 0], "a* (green-red)"),
        ("std_lab", 2, axes[0, 1], "b* (blue-yellow)"),
        ("hue_only", 0, axes[0, 2], "LCh Hue (deg)"),
        ("hsv_hue", 0, axes[1, 0], "HSV Hue (deg)"),
        ("lch", 1, axes[1, 1], "C* (chroma)"),
        ("ab_diff", 0, axes[1, 2], "a* − b*"),
        ("norm_rgb", 0, axes[2, 0], "r = R/(R+G+B)"),
        ("norm_rgb", 1, axes[2, 1], "g = G/(R+G+B)"),
        ("ab_ratio", 0, axes[2, 2], "a* / b*"),
    ]
    for key, idx, ax, title in items:
        x_r = feats_r_all[key][:, idx]
        x_o = feats_o_all[key][:, idx]
        ax.hist(x_r, bins=35, alpha=0.5, color="red")
        ax.hist(x_o, bins=35, alpha=0.5, color="orange")
        res = best_threshold_loocv(x_r, x_o)
        ax.axvline(res["threshold"], color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{title}  (acc={res['accuracy']:.3f})", fontsize=10)
        ax.set_yticks([])

    fig.suptitle("Red vs Orange: All Feature Spaces", fontsize=14)
    fig.tight_layout()
    path = OUTPUT_DIR / "space_comparison.png"
    fig.savefig(str(path), dpi=150)
    plt.close(fig)
    print(f"  saved {path.name}")


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("Red/Orange Separation Study")
    print(f"  data: {ANNOTATIONS_PATH}")
    print(f"  output: {OUTPUT_DIR}")
    print("=" * 60)

    # 加载
    bgr_r, bgr_o, lab_r, lab_o = load_data()
    print(f"\nLoaded: Red={len(bgr_r)}, Orange={len(bgr_o)}")
    print(f"  from {ANNOTATIONS_PATH}")

    # 转换所有空间
    print("\nConverting color spaces...")
    feats_r = convert_all(bgr_r)
    feats_o = convert_all(bgr_o)

    # 移除 ocv_lab (只用于参考, 不参与评估)
    del feats_r["ocv_lab"]
    del feats_o["ocv_lab"]

    # 逐空间评估
    print("\nEvaluating each space...")
    report = {"total_r": len(bgr_r), "total_o": len(bgr_o), "spaces": {}}

    for name in sorted(feats_r.keys()):
        result = evaluate_space(name, feats_r[name], feats_o[name])
        report["spaces"][name] = result

        # 打印摘要
        best_dim = max(result["per_dim"].items(), key=lambda x: x[1]["accuracy"])
        print(f"\n  [{name}] dim={result['dim']}  Bhattacharyya={result['bhattacharyya']}")
        print(f"    best 1D: {best_dim[0]} acc={best_dim[1]['accuracy']}")
        if "mahal_loocv" in result:
            print(f"    mahal LOOCV: acc={result['mahal_loocv']['accuracy']} "
                  f"(R={result['mahal_loocv']['r_accuracy']}, O={result['mahal_loocv']['o_accuracy']})")

    # 找全局最优
    best_overall = None
    best_acc = 0
    for sname, sresult in report["spaces"].items():
        for dname, dresult in sresult["per_dim"].items():
            if dresult["accuracy"] > best_acc:
                best_acc = dresult["accuracy"]
                best_overall = (sname, dname, dresult)
        if "mahal_loocv" in sresult and sresult["mahal_loocv"]["accuracy"] > best_acc:
            best_acc = sresult["mahal_loocv"]["accuracy"]
            best_overall = (sname, "mahal_loocv", sresult["mahal_loocv"])

    print("\n" + "=" * 60)
    print(f"BEST: {best_overall[0]} / {best_overall[1]}")
    print(f"  accuracy = {best_overall[2]['accuracy']}")
    if best_acc >= 0.95:
        print("  ✓ ≥95% target ACHIEVED")
    else:
        print(f"  ✗ <95% target (best = {best_acc:.3f})")
    print("=" * 60)

    report["best"] = {"space": best_overall[0], "dim": best_overall[1],
                       "accuracy": float(best_overall[2]["accuracy"])}
    report["target_95"] = bool(best_acc >= 0.95)

    # 保存报告 (递归转纯 Python 类型)
    report_path = OUTPUT_DIR / "report.json"
    with open(report_path, "w") as f:
        json.dump(pyify(report), f, ensure_ascii=False, indent=2)
    print(f"\nReport saved to {report_path}")

    # 可视化
    print("\nGenerating plots...")
    plot_hue_comparison(feats_r, feats_o)
    plot_all_spaces(feats_r, feats_o)

    # 最好空间的 2D 散点
    if best_overall[1] == "mahal_loocv":
        best_key = best_overall[0]
        if feats_r[best_key].shape[1] >= 2:
            plot_2d_scatter(feats_r[best_key], feats_o[best_key],
                            f"{best_key}[0]", f"{best_key}[1]",
                            f"scatter_{best_key}.png")

    # 标准 Lab a*b* 散点
    plot_2d_scatter(feats_r["std_lab"][:, 1:], feats_o["std_lab"][:, 1:],
                    "a*", "b*", "scatter_ab_plane.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
