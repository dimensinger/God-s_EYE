#!/usr/bin/env python3
"""Render a real full412 Locator + A192 example with manual GT comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.prepare_aligned_roi_dataset import crop_resize


BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#007A59"
PURPLE = "#8E5AA9"
INK = "#20252B"
MUTED = "#66717A"


def setup_style() -> None:
    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        mpl.rcParams["font.family"] = font_manager.FontProperties(
            fname=str(font_path)
        ).get_name()
    mpl.rcParams.update({
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def combined_frame_stats(row: dict) -> tuple[int, int, int, float, float]:
    gt = pred = tp5 = 0
    errors = []
    for kind in ("center", "vertex"):
        metrics = row["a192_metrics"][kind]
        gt += int(metrics["ground_truth_count"])
        pred += int(metrics["prediction_count"])
        tp5 += int(metrics["correct_at_5px"])
        errors.extend(float(match["distance_px"]) for match in metrics["matches"])
    f1 = 2.0 * tp5 / (gt + pred) if gt + pred else 1.0
    mean_epe = float(np.mean(errors)) if errors else float("inf")
    return gt, pred, tp5, f1, mean_epe


def select_median_example(rows: list[dict]) -> tuple[dict, dict]:
    candidates = []
    for row in rows:
        gt, pred, tp5, f1, mean_epe = combined_frame_stats(row)
        if row["roi_count"] == 1 and gt >= 5 and np.isfinite(mean_epe):
            candidates.append((row, gt, pred, tp5, f1, mean_epe))
    if not candidates:
        raise RuntimeError("no eligible single-ROI real frame")
    median_epe = float(np.median([item[5] for item in candidates]))
    selected = min(candidates, key=lambda item: (
        abs(item[5] - median_epe), str(item[0]["sample_id"])))
    row, gt, pred, tp5, f1, mean_epe = selected
    return row, {
        "rule": "single predicted ROI; at least 5 manual GT points; closest to eligible median matched EPE",
        "eligible_frames": len(candidates),
        "eligible_median_epe_px": median_epe,
        "selected_mean_epe_px": mean_epe,
        "selected_gt_count": gt,
        "selected_prediction_count": pred,
        "selected_tp5": tp5,
        "selected_f1_at_5px": f1,
    }


def image_record_map(records: list[dict]) -> dict[str, dict]:
    return {str(record["sample_id"]): record for record in records
            if record.get("split") == "development"}


def local_image_path(record: dict) -> Path:
    for key_path in (("image", "local_path"), ("image", "path"),
                     ("source_image", "local_path")):
        value = record
        for key in key_path:
            value = value.get(key) if isinstance(value, dict) else None
        if value and Path(value).exists():
            return Path(value)
    raise FileNotFoundError(f"no local image for sample {record['sample_id']}")


def panel_title(ax, letter: str, title: str, subtitle: str) -> None:
    ax.text(0.0, 1.06, letter, transform=ax.transAxes, fontsize=15,
            fontweight="bold", color=INK, va="bottom")
    ax.text(0.055, 1.06, title, transform=ax.transAxes, fontsize=12,
            fontweight="bold", color=INK, va="bottom")
    ax.text(0.055, 1.015, subtitle, transform=ax.transAxes, fontsize=8.2,
            color=MUTED, va="top")


def show_bgr(ax, image: np.ndarray) -> None:
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_xticks([]); ax.set_yticks([])


def full_to_crop(points: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    side = float(high[0] - low[0])
    return (points - low.reshape(1, 2)) * (192.0 / side)


def draw_locator(ax, frame, row, record, low, high):
    panel_title(ax, "A", "真实高清帧：L256定位", "蓝色实线=定位器；白色虚线=人工GT；橙色点线=送入A192的外扩ROI")
    show_bgr(ax, frame)
    predicted = np.asarray(row["boxes_xyxy"][0], float)
    gt_box = np.asarray(record["cube_instances"][0]["bbox_xyxy"], float)
    for box, color, style, width in (
        (predicted, BLUE, "-", 2.5),
        (gt_box, "white", "--", 1.8),
    ):
        ax.add_patch(Rectangle(box[:2], box[2]-box[0], box[3]-box[1],
                               fill=False, edgecolor=color, linestyle=style,
                               linewidth=width))
    ax.add_patch(Rectangle(low, high[0]-low[0], high[1]-low[1], fill=False,
                           edgecolor=ORANGE, linestyle=(0, (2, 2)), linewidth=2.0))
    ax.text(predicted[0], max(5, predicted[1]-12),
            f"cube {row['box_scores'][0]:.3f}", color=BLUE, fontsize=9,
            fontweight="bold", bbox=dict(facecolor="white", alpha=.8,
                                         edgecolor="none", pad=2))


def draw_roi(ax, crop, row, low, high):
    panel_title(ax, "B", "真实A192输入", "预测框外扩1.20倍后裁成正方形，再缩放为192×192")
    show_bgr(ax, crop)
    points = np.asarray([item["xy_full"] for item in row["a192_points"]], float)
    mapped = full_to_crop(points, low, high)
    kinds = [item["kind"] for item in row["a192_points"]]
    for kind, color, marker in (("center", GREEN, "o"), ("vertex", ORANGE, "x")):
        subset = mapped[np.asarray([value == kind for value in kinds])]
        if len(subset):
            ax.scatter(subset[:, 0], subset[:, 1], s=55, marker=marker,
                       facecolors="none" if marker == "o" else color,
                       edgecolors=color if marker == "o" else None,
                       color=None if marker == "o" else color,
                       linewidths=2.0)
    ax.text(4, 187, "模型实际输入", color="white", fontsize=8.5,
            fontweight="bold", va="top",
            bbox=dict(facecolor=INK, alpha=.72, edgecolor="none", pad=2))


def draw_heatmaps(ax, heat_logits):
    panel_title(
        ax,
        "C",
        "A192真实输出热图",
        "真实sigmoid概率；非线性色标增强可见性，白色符号与0.50等值线标出解码峰",
    )
    ax.axis("off")
    probabilities = sigmoid(heat_logits)
    peak_records = []
    for class_id in range(2):
        local = probabilities[class_id] == cv2.dilate(
            probabilities[class_id], np.ones((3, 3), np.uint8))
        ys, xs = np.where(local & (probabilities[class_id] >= .5))
        peak_records.append((xs, ys))
    # Keep the colorbar in a dedicated axis. PowerNorm changes only how the
    # probabilities are coloured; peak locations and values remain untouched.
    subaxes = [ax.inset_axes([.015, .12, .415, .76]),
               ax.inset_axes([.485, .12, .415, .76])]
    colorbar_ax = ax.inset_axes([.925, .18, .022, .64])
    titles = ("中心点 heatmap", "角点 heatmap")
    markers = ("o", "D")
    norm = mpl.colors.PowerNorm(gamma=.38, vmin=0.0, vmax=1.0)
    image_artist = None
    for class_id, sub in enumerate(subaxes):
        image_artist = sub.imshow(probabilities[class_id], origin="upper",
                                  cmap="inferno", norm=norm,
                                  interpolation="nearest")
        xs, ys = peak_records[class_id]
        if len(xs):
            sub.contour(probabilities[class_id], levels=[.5], colors="white",
                        linewidths=.85, alpha=.9)
        # Large hollow markers preserve the peak underneath. A dark outer
        # stroke and white inner stroke remain legible at both ends of the map.
        sub.scatter(xs, ys, s=175, marker=markers[class_id],
                    facecolors="none", edgecolors=INK, linewidths=4.2)
        sub.scatter(xs, ys, s=135, marker=markers[class_id],
                    facecolors="none", edgecolors="white", linewidths=2.4)
        for x, y in zip(xs, ys):
            probability = float(probabilities[class_id, y, x])
            sub.annotate(f"{probability:.2f}", (x, y), xytext=(5, -6),
                         textcoords="offset points", color="white", fontsize=6.5,
                         fontweight="bold",
                         bbox=dict(facecolor=INK, alpha=.78,
                                   edgecolor="none", pad=.8))
        sub.set_title(titles[class_id], fontsize=9, color=INK)
        sub.set_xticks([]); sub.set_yticks([])
    colorbar = ax.figure.colorbar(image_artist, cax=colorbar_ax,
                                 orientation="vertical")
    colorbar.set_ticks([0, .05, .25, .5, .75, 1.0])
    colorbar.set_label("真实概率（非线性色标）", fontsize=7.5, labelpad=5)
    colorbar.ax.tick_params(labelsize=7)


def draw_comparison(ax, crop, row, record, low, high):
    gt, pred, tp5, f1, mean_epe = combined_frame_stats(row)
    panel_title(ax, "D", "A192预测与人工GT比较",
                f"GT={gt}，预测={pred}，5px内正确={tp5}，F1@5={f1*100:.1f}%，匹配平均误差={mean_epe:.2f}px")
    show_bgr(ax, crop)
    for kind, color, gt_marker, pred_marker in (
        ("center", GREEN, "o", "+"),
        ("vertex", ORANGE, "D", "x"),
    ):
        gt_items = [item for item in record.get("points", []) if item["kind"] == kind]
        pred_items = [item for item in row["a192_points"] if item["kind"] == kind]
        gt_full = np.asarray([item["xy_original_px"] for item in gt_items], float).reshape(-1, 2)
        pred_full = np.asarray([item["xy_full"] for item in pred_items], float).reshape(-1, 2)
        gt_crop = full_to_crop(gt_full, low, high)
        pred_crop = full_to_crop(pred_full, low, high)
        if len(gt_crop):
            ax.scatter(gt_crop[:, 0], gt_crop[:, 1], s=80, marker=gt_marker,
                       facecolors="none", edgecolors=color, linewidths=2.2, zorder=5)
        if len(pred_crop):
            ax.scatter(pred_crop[:, 0], pred_crop[:, 1], s=75, marker=pred_marker,
                       color=PURPLE, linewidths=2.2, zorder=6)
        for match in row["a192_metrics"][kind]["matches"]:
            g = gt_crop[int(match["gt_index"])]
            p = pred_crop[int(match["prediction_index"])]
            ax.plot([g[0], p[0]], [g[1], p[1]], color=INK, lw=1.1,
                    linestyle=(0, (2, 1)), zorder=4)
            midpoint = (g + p) / 2
            ax.text(midpoint[0]+2, midpoint[1]-2,
                    f"{float(match['distance_px']):.1f}px", color=INK, fontsize=7,
                    bbox=dict(facecolor="white", alpha=.75,
                              edgecolor="none", pad=.6), zorder=7)
    handles = [
        Line2D([], [], color=GREEN, marker="o", markerfacecolor="none",
               linestyle="None", markersize=7, markeredgewidth=1.8,
               label="人工GT中心"),
        Line2D([], [], color=ORANGE, marker="D", markerfacecolor="none",
               linestyle="None", markersize=6, markeredgewidth=1.8,
               label="人工GT角点"),
        Line2D([], [], color=PURPLE, marker="+", linestyle="None",
               markersize=9, markeredgewidth=2, label="A192预测"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=7.5,
              framealpha=.88, ncol=3)


def build_figure(frame, crop, row, record, low, high, heat_logits, selection):
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.0), layout="constrained")
    fig.suptitle("真实样本上的定位器 + A192识别过程", fontsize=20,
                 fontweight="bold", color=INK)
    fig.text(.5, .955,
             f"full412开发集，sample_id={row['sample_id']}；按中位匹配误差自动选取，非人工挑选",
             ha="center", fontsize=9, color=MUTED)
    draw_locator(axes[0, 0], frame, row, record, low, high)
    draw_roi(axes[0, 1], crop, row, low, high)
    draw_heatmaps(axes[1, 0], heat_logits)
    draw_comparison(axes[1, 1], crop, row, record, low, high)
    fig.text(.01, .008,
             "数据来源：真实图像＋人工LabelMe关键点GT；定位框、A192热图和预测点来自已缓存的真实OpenVINO推理。"
             "图像仅做显示缩放，评分始终在原图像素坐标计算。",
             fontsize=8, color=MUTED)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-id")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    rows = read_jsonl(args.cache / "rows.jsonl")
    if args.sample_id:
        row = next(item for item in rows if str(item["sample_id"]) == args.sample_id)
        gt, pred, tp5, f1, mean_epe = combined_frame_stats(row)
        selection = {"rule": "explicit sample_id", "eligible_frames": None,
                     "selected_gt_count": gt, "selected_prediction_count": pred,
                     "selected_tp5": tp5, "selected_f1_at_5px": f1,
                     "selected_mean_epe_px": mean_epe}
    else:
        row, selection = select_median_example(rows)
    records = image_record_map(read_jsonl(args.manifest))
    record = records[str(row["sample_id"])]
    image_path = local_image_path(record)
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"failed to decode {image_path}")
    raw_meta = row["a192_raw_rois"][0]
    low = np.asarray(raw_meta["low"], dtype=int)
    high = np.asarray(raw_meta["high"], dtype=int)
    crop = crop_resize(frame, low, high, 192)
    raw_path = args.cache / row["a192_raw_file"]
    with np.load(raw_path) as raw:
        heat_logits = np.asarray(raw[raw_meta["heat_key"]], dtype=np.float32)
    if heat_logits.shape != (2, 96, 96):
        raise ValueError(f"unexpected heatmap shape {heat_logits.shape}")

    outputs = [args.output_dir / f"real_locator_a192_{row['sample_id']}.{suffix}"
               for suffix in ("png", "svg")]
    manifest_path = args.output_dir / f"real_locator_a192_{row['sample_id']}_manifest.json"
    existing = [path for path in outputs + [manifest_path] if path.exists()]
    if existing and not args.force:
        parser.error("refusing to overwrite: " + ", ".join(map(str, existing)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure = build_figure(frame, crop, row, record, low, high, heat_logits, selection)
    figure.savefig(outputs[0], dpi=180, facecolor="white", metadata={
        "Title": "Real Locator + A192 inference example",
        "Description": "Real full412 image, cached OpenVINO inference, and manual keypoint GT",
    })
    figure.savefig(outputs[1], facecolor="white")
    plt.close(figure)
    payload = {
        "schema": "real-locator-a192-example-v1",
        "sample_id": row["sample_id"],
        "image_path": str(image_path.resolve()),
        "selection": selection,
        "data_scope": "full412 development; not blind",
        "locator": {"box_xyxy": row["boxes_xyxy"][0],
                    "confidence": row["box_scores"][0]},
        "roi": {"low_xy": low.tolist(), "high_xy": high.tolist(),
                "network_input": [192, 192]},
        "a192_raw": {"path": str(raw_path.resolve()),
                     "heatmap_shape": list(heat_logits.shape),
                     "decode_threshold": 0.5},
        "ground_truth": "manual LabelMe points in evaluation manifest",
        "outputs": [str(path.resolve()) for path in outputs],
        "source_code": str(Path(__file__).resolve()),
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    for path in outputs + [manifest_path]:
        print(path.resolve())


if __name__ == "__main__":
    main()
