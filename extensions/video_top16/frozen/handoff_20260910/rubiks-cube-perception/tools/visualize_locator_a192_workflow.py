#!/usr/bin/env python3
"""Create an explanatory Locator + A192 workflow figure.

The scene, feature maps, and offsets are schematic.  The timing annotations are
the measured full412 three-pass CPU medians from the A192 fallback experiment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np


BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#007A59"
INK = "#20252B"
MUTED = "#68717A"
PALE = "#F3F5F7"
GRID = "#C8CED4"


def setup_font() -> None:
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


def bilinear(quad: np.ndarray, u: float, v: float) -> np.ndarray:
    a, b, c, d = quad
    return ((1-u)*(1-v)*a + u*(1-v)*b + u*v*c + (1-u)*v*d)


def draw_face(ax, quad, fill, edge=INK, linewidth=1.2, grid=True):
    quad = np.asarray(quad, float)
    ax.add_patch(Polygon(quad, closed=True, facecolor=fill,
                         edgecolor=edge, linewidth=linewidth, joinstyle="round"))
    if grid:
        for fraction in (1/3, 2/3):
            first = bilinear(quad, fraction, 0)
            second = bilinear(quad, fraction, 1)
            ax.plot([first[0], second[0]], [first[1], second[1]],
                    color=edge, lw=0.75)
            first = bilinear(quad, 0, fraction)
            second = bilinear(quad, 1, fraction)
            ax.plot([first[0], second[0]], [first[1], second[1]],
                    color=edge, lw=0.75)


def cube_geometry(origin=(0, 0), scale=1.0):
    ox, oy = origin
    front = np.array([[0, 0], [2.5, 0.15], [2.5, 2.55], [0, 2.35]])
    top = np.array([[0, 2.35], [2.5, 2.55], [3.45, 3.35], [0.9, 3.18]])
    right = np.array([[2.5, 0.15], [3.45, 0.85], [3.45, 3.35], [2.5, 2.55]])
    transform = lambda q: q * scale + np.array([ox, oy])
    return transform(front), transform(top), transform(right)


def draw_cube(ax, origin=(0, 0), scale=1.0, alpha=1.0):
    front, top, right = cube_geometry(origin, scale)
    draw_face(ax, front, (0.80, 0.91, 0.98, alpha))
    draw_face(ax, top, (0.94, 0.88, 0.67, alpha))
    draw_face(ax, right, (0.87, 0.90, 0.92, alpha))
    return front, top, right


def keypoints_from_faces(faces):
    front, top, right = faces
    centers = np.array([
        bilinear(front, .5, .5), bilinear(top, .5, .5), bilinear(right, .5, .5)
    ])
    vertices = np.array([
        front[0], front[1], front[3], top[2], right[1], right[2]
    ])
    return centers, vertices


def panel_label(ax, letter, title, subtitle=None):
    ax.text(0.0, 1.04, letter, transform=ax.transAxes, fontsize=15,
            fontweight="bold", color=INK, va="bottom")
    ax.text(0.08, 1.04, title, transform=ax.transAxes, fontsize=12,
            fontweight="bold", color=INK, va="bottom")
    if subtitle:
        ax.text(0.08, 0.985, subtitle, transform=ax.transAxes, fontsize=8.5,
                color=MUTED, va="top")


def arrow_between(fig, left_ax, right_ax, text):
    left = left_ax.get_position()
    right = right_ax.get_position()
    y = (left.y0 + left.y1) / 2
    start = (left.x1 + 0.006, y)
    end = (right.x0 - 0.006, y)
    arrow = FancyArrowPatch(start, end, transform=fig.transFigure,
                            arrowstyle="-|>", mutation_scale=12,
                            lw=1.5, color=MUTED)
    fig.add_artist(arrow)
    fig.text((start[0]+end[0])/2, y+0.018, text, ha="center", va="bottom",
             fontsize=7.5, color=MUTED)


def draw_locator_panel(ax):
    panel_label(ax, "A", "定位器查看整张高清图", "示意场景；蓝框是L256输出")
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 16, 9, facecolor="#E9EDF0", edgecolor=GRID))
    ax.add_patch(Rectangle((1.0, 1.0), 3.2, 5.7, facecolor="#D9DEE2", edgecolor="none"))
    ax.add_patch(Rectangle((11.5, 0.8), 3.0, 2.0, facecolor="#D4DADF", edgecolor="none"))
    faces = draw_cube(ax, origin=(7.0, 2.3), scale=1.0)
    all_points = np.vstack(faces)
    low = all_points.min(axis=0) - .35
    high = all_points.max(axis=0) + .35
    ax.add_patch(Rectangle(low, *(high-low), fill=False, edgecolor=BLUE,
                           lw=2.5, linestyle=(0, (5, 2))))
    ax.text(low[0], high[1]+.18, "cube  0.96", color=BLUE, fontsize=9,
            fontweight="bold")
    ax.text(.5, .35, "输入：解码后的BGR高清帧", color=MUTED, fontsize=8)
    ax.text(15.5, .35, "p50 ≈ 3.8 ms", color=BLUE, fontsize=8,
            ha="right", fontweight="bold")


def draw_roi_panel(ax):
    panel_label(ax, "B", "外扩、裁剪并缩放", "魔方在192×192中占据主要区域")
    ax.set_xlim(0, 192); ax.set_ylim(0, 192); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 192, 192, facecolor=PALE, edgecolor=BLUE, lw=2))
    faces = draw_cube(ax, origin=(18, 15), scale=44)
    centers, vertices = keypoints_from_faces(faces)
    ax.scatter(centers[:, 0], centers[:, 1], s=70, facecolor="white",
               edgecolor=GREEN, linewidth=2.2, marker="o", zorder=5)
    ax.scatter(vertices[:, 0], vertices[:, 1], s=70, color=VERMILION,
               linewidth=2.1, marker="x", zorder=5)
    ax.text(6, 181, "192×192 ROI", color=BLUE, fontsize=9, fontweight="bold")
    ax.text(6, 6, "○ 中心点候选    × 角点候选", color=INK, fontsize=8)
    return centers, vertices


def draw_pyramid_panel(ax):
    panel_label(ax, "C", "A192多尺度特征金字塔", "细节位置与整体魔方结构在96×96上融合")
    ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
    blocks = [
        (0.3, 3.0, 1.35, 1.7, "输入\n192²×3", "#E9EDF0"),
        (2.1, 2.7, 1.4, 2.3, "浅层\n96²×24", "#CFE8F3"),
        (4.0, 3.05, 1.4, 1.6, "中层\n48²×48", "#9CCEE2"),
        (5.9, 3.35, 1.4, 1.05, "深层\n24²×96", "#5FA8C9"),
        (8.1, 2.7, 1.55, 2.3, "融合\n96²×32", "#D5EEE6"),
    ]
    for x, y, w, h, label, color in blocks:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                    facecolor=color, edgecolor=INK, lw=1.1))
        ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=9,
                color=INK, fontweight="bold")
    for first, second in zip(blocks[:-1], blocks[1:]):
        ax.annotate("", xy=(second[0]-.08, second[1]+second[3]/2),
                    xytext=(first[0]+first[2]+.08, first[1]+first[3]/2),
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color=MUTED))
    for source in blocks[1:4]:
        ax.plot([source[0]+source[2]/2, source[0]+source[2]/2, 8.0],
                [source[1]-.1, 1.55, 1.55], color=BLUE, lw=.9,
                linestyle=(0, (3, 2)))
    ax.text(5.0, 1.15, "1×1变为32通道＋双线性上采样＋相加",
            fontsize=8, color=BLUE, ha="center")
    ax.text(5.0, .35, "约50.5万参数", fontsize=9, color=INK,
            ha="center", fontweight="bold")


def gaussian_map(points, size=96, sigma=2.0):
    yy, xx = np.mgrid[:size, :size]
    heat = np.zeros((size, size), float)
    for x, y in points:
        heat = np.maximum(heat, np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma*sigma)))
    return heat


def draw_heatmap_panel(ax, centers, vertices):
    panel_label(ax, "D", "两张关键点热图", "亮峰表示可能存在关键点；图为原理示意")
    ax.axis("off")
    c = centers / 2.0
    v = vertices / 2.0
    c_heat = gaussian_map(c)
    v_heat = gaussian_map(v)
    left = ax.inset_axes([0.02, .05, .46, .84])
    right = ax.inset_axes([.52, .05, .46, .84])
    for sub, heat, points, title, marker in (
        (left, c_heat, c, "中心 heatmap", "o"),
        (right, v_heat, v, "角点 heatmap", "x"),
    ):
        sub.imshow(heat, origin="lower", cmap="cividis", vmin=0, vmax=1,
                   interpolation="nearest")
        sub.scatter(points[:, 0], points[:, 1], s=25, marker=marker,
                    facecolors="none" if marker == "o" else "white",
                    edgecolors="white" if marker == "o" else None,
                    color=None if marker == "o" else "white", linewidths=1.2)
        sub.set_title(title, fontsize=8.5, color=INK, pad=3)
        sub.set_xticks([]); sub.set_yticks([])
        for spine in sub.spines.values(): spine.set_edgecolor(INK)


def draw_offset_panel(ax):
    panel_label(ax, "E", "偏移头恢复小数坐标", "先找峰值格子，再预测格子内的dx、dy")
    ax.set_xlim(29.5, 34.5); ax.set_ylim(42.5, 47.5); ax.set_aspect("equal")
    ax.set_xticks(range(30, 35)); ax.set_yticks(range(43, 48))
    ax.grid(True, color=GRID, lw=1); ax.tick_params(labelsize=7, colors=MUTED)
    ax.scatter([32], [45], s=75, facecolor="white", edgecolor=BLUE,
               linewidth=2, zorder=4, label="热图峰值格子")
    refined = np.array([32.72, 45.18])
    ax.annotate("", xy=refined, xytext=(32, 45),
                arrowprops=dict(arrowstyle="-|>", color=VERMILION, lw=2))
    ax.scatter(*refined, s=75, marker="x", color=VERMILION,
               linewidth=2.2, zorder=5)
    ax.text(32.84, 45.35, "dx=0.72\ndy=0.18", fontsize=8, color=VERMILION)
    ax.text(29.7, 42.72, "归一化坐标 = (格子＋偏移) / 96",
            fontsize=8, color=INK)
    ax.set_xlabel("热图x", fontsize=8); ax.set_ylabel("热图y", fontsize=8)


def draw_result_panel(ax):
    panel_label(ax, "F", "映射回原图并交给位姿求解", "输出只有点，不输出检测框或mask")
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 16, 9, facecolor="#E9EDF0", edgecolor=GRID))
    faces = draw_cube(ax, origin=(7.0, 2.3), scale=1.0)
    centers, vertices = keypoints_from_faces(faces)
    ax.scatter(centers[:, 0], centers[:, 1], s=55, facecolor="white",
               edgecolor=GREEN, linewidth=2, marker="o", zorder=5)
    ax.scatter(vertices[:, 0], vertices[:, 1], s=55, color=VERMILION,
               linewidth=2, marker="x", zorder=5)
    ax.text(.45, 1.3, "x原图 = ROI左边 + x归一化 × ROI边长",
            fontsize=8.2, color=INK)
    ax.text(.45, .8, "y原图 = ROI上边 + y归一化 × ROI边长",
            fontsize=8.2, color=INK)
    ax.text(.45, .3, "○ center   × vertex   →   几何位姿求解器",
            fontsize=8.2, color=INK)
    ax.text(15.5, .35, "整链p50 ≈ 9.4 ms", color=GREEN,
            fontsize=8, ha="right", fontweight="bold")


def build_figure():
    setup_font()
    with mpl.rc_context({"font.size": 9}):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8.3),
                                 layout="constrained")
        fig.suptitle("定位器 + A192：从高清画面到魔方关键点",
                     fontsize=20, fontweight="bold", color=INK)
        fig.text(.5, .948,
                 "流程结构示意；延迟为本机CPU、OpenVINO四线程、full412三遍实测p50",
                 ha="center", fontsize=9, color=MUTED)
        draw_locator_panel(axes[0, 0])
        centers, vertices = draw_roi_panel(axes[0, 1])
        draw_pyramid_panel(axes[0, 2])
        draw_heatmap_panel(axes[1, 0], centers, vertices)
        draw_offset_panel(axes[1, 1])
        draw_result_panel(axes[1, 2])
        arrow_between(fig, axes[0, 0], axes[0, 1], "bbox→ROI")
        arrow_between(fig, axes[0, 1], axes[0, 2], "192×192")
        arrow_between(fig, axes[1, 0], axes[1, 1], "3×3局部峰值")
        arrow_between(fig, axes[1, 1], axes[1, 2], "坐标恢复")
        fig.text(.01, .01,
                 "说明：场景、热图和偏移为教学示意，不是某一真实帧的模型输出。"
                 "中心/角点分别用圆形/叉号冗余编码。",
                 fontsize=8, color=MUTED)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    outputs = [args.output_dir / f"locator_a192_workflow.{suffix}"
               for suffix in ("png", "svg")]
    manifest = args.output_dir / "locator_a192_workflow_manifest.json"
    existing = [path for path in outputs + [manifest] if path.exists()]
    if existing and not args.force:
        parser.error("refusing to overwrite: " + ", ".join(map(str, existing)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig = build_figure()
    fig.savefig(outputs[0], dpi=180, facecolor="white", metadata={
        "Title": "Locator + A192 workflow",
        "Description": "Explanatory schematic; not raw model output",
    })
    fig.savefig(outputs[1], facecolor="white")
    plt.close(fig)
    manifest.write_text(json.dumps({
        "schema": "locator-a192-explainer-v1",
        "figure_type": "explanatory schematic",
        "outputs": [str(path.resolve()) for path in outputs],
        "source_code": str(Path(__file__).resolve()),
        "illustrative_elements": ["scene", "ROI", "heatmaps", "offset vector"],
        "measured_annotations": {
            "source": "artifacts/a192_gated_fallback_v1/benchmarks/cpu_3pass_run002/summary.json",
            "locator_p50_ms_rounded": 3.8,
            "a192_point_stage_p50_ms_rounded": 5.5,
            "pipeline_p50_ms_rounded": 9.4,
        },
        "color_and_marker_mapping": {
            "locator": "blue dashed rectangle",
            "center": "green outlined circle",
            "vertex": "vermillion x",
        },
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for path in outputs + [manifest]:
        print(path.resolve())


if __name__ == "__main__":
    main()
