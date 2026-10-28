"""Explain development scene 0103 with GT and prediction drawn separately."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image

from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.geometry_metric import candidate_geometry_state
from tools.top64_uniform_error.recall_v2.iou_layer import (
    prepare_gt, render_prediction, score_candidate,
)


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/pose_joint_error_v1/20260922_run001"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#7A3E9D"
GRAY = "#777777"
BLACK = "#111111"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_key(path: Path, key: str) -> dict:
    return next(row for row in read_jsonl(path) if row["frame_key"] == key)


def polygons(rendered, physical_id: int | None = None) -> list[np.ndarray]:
    result = []
    items = rendered.regions_by_physical_id.items()
    for ident, region in items:
        if physical_id is not None and int(ident) != int(physical_id):
            continue
        for polygon in region.polygons_xy:
            arr = np.asarray(polygon, float)
            if len(arr) >= 3 and np.isfinite(arr).all():
                result.append(arr)
    return result


def draw_all(ax, rendered, color, linestyle="-", alpha=0.72, linewidth=1.0):
    for poly in polygons(rendered):
        closed = np.vstack([poly, poly[0]])
        ax.plot(closed[:, 0], closed[:, 1], color=color, linestyle=linestyle,
                linewidth=linewidth, alpha=alpha, zorder=2)


def draw_highlight(ax, rendered, ident, color, hatch=None, alpha=0.24, zorder=3):
    for poly in polygons(rendered, ident):
        ax.add_patch(Polygon(poly, closed=True, facecolor=color, edgecolor=color,
                             alpha=alpha, linewidth=2.0, hatch=hatch, zorder=zorder))


def set_common_view(ax, low, high):
    span = np.maximum(high-low, 20.0)
    pad = max(span) * 0.08
    ax.set_xlim(low[0]-pad, high[0]+pad)
    ax.set_ylim(high[1]+pad, low[1]-pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])


def observed_points(observation):
    centers = np.asarray(observation.get("centers_xy", []), float).reshape(-1, 2)
    vertices = np.asarray(observation.get("vertices_xy", []), float).reshape(-1, 2)
    return centers, vertices


def draw_observed(ax, observation):
    centers, vertices = observed_points(observation)
    if len(centers):
        ax.scatter(centers[:, 0], centers[:, 1], s=48, marker="o",
                   facecolors="none", edgecolors=GREEN, linewidths=1.6, zorder=5)
    if len(vertices):
        ax.scatter(vertices[:, 0], vertices[:, 1], s=52, marker="^",
                   facecolors="none", edgecolors=PURPLE, linewidths=1.5, zorder=5)


def prepare_variant(group: str):
    key = f"development:0103:{group}"
    gt = load_key(RUN / f"p2/development/{group}/hidden_gt.jsonl", key)
    obs = load_key(RUN / f"p2/development/{group}/observations.jsonl", key)
    pred = load_key(RUN / f"p3/B0_{group}/predictions.jsonl", key)
    judge = load_key(RUN / f"p3/judge_B0_{group}/rows.jsonl", key)
    candidate = pred["candidates"][int(judge["gt_keypoint"]["best_candidate_index"])]
    scene = scene_from_gt(gt["scene"])
    _, rendered = render_prediction(scene, candidate, scale=1)
    score = score_candidate(scene, candidate, prepare_gt(scene))
    worst = min(score["pairs"], key=lambda pair: pair["iou"])
    return {
        "group": group, "key": key, "gt": gt, "obs": obs, "candidate": candidate,
        "scene": scene, "pred_render": rendered, "score": score, "worst": worst,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=RUN / "figures/scene0103_pose_detail")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    png = out / "scene0103_gt_vs_prediction_detail.png"
    svg = out / "scene0103_gt_vs_prediction_detail.svg"
    if not args.force and (png.exists() or svg.exists()):
        parser.error("output exists; use --force to replace derived files")
    out.mkdir(parents=True, exist_ok=True)

    variants = [prepare_variant("L"), prepare_variant("LM")]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 4, figsize=(21, 11.5), layout="constrained")
    fig.suptitle(
        "Why scene 0103 misses the strict facelet-IoU criterion\n"
        "GT and prediction are separated; all full-scene panels share one coordinate range",
        fontsize=16, fontweight="bold",
    )

    records = []
    for row, item in enumerate(variants):
        scene = item["scene"]
        gt_render = scene.gt_render
        pred_render = item["pred_render"]
        pair = item["worst"]
        gid, pid = int(pair["gt_id"]), int(pair["pred_id"])

        all_xy = polygons(gt_render) + polygons(pred_render)
        centers, vertices = observed_points(item["obs"])
        if len(centers): all_xy.append(centers)
        if len(vertices): all_xy.append(vertices)
        stacked = np.vstack(all_xy)
        low, high = stacked.min(axis=0), stacked.max(axis=0)

        ax = axes[row, 0]
        draw_all(ax, gt_render, BLUE, "-", 0.85, 1.15)
        draw_highlight(ax, gt_render, gid, BLUE, alpha=0.33)
        gt_centers = np.asarray(scene.centers_xy)[scene.gt_visible_center_mask]
        gt_vertices = np.asarray(scene.corners_xy)[scene.gt_visible_corner_mask]
        if len(gt_centers): ax.scatter(gt_centers[:, 0], gt_centers[:, 1], marker="+", c=BLACK, s=38, zorder=5)
        if len(gt_vertices): ax.scatter(gt_vertices[:, 0], gt_vertices[:, 1], marker="x", c=GRAY, s=34, zorder=5)
        set_common_view(ax, low, high)
        ax.set_title(f"GT only\nworst-matched GT facelet {gid}", fontsize=11)

        ax = axes[row, 1]
        draw_all(ax, pred_render, ORANGE, "--", 0.9, 1.15)
        draw_highlight(ax, pred_render, pid, ORANGE, hatch="///", alpha=0.27)
        draw_observed(ax, item["obs"])
        state = candidate_geometry_state(item["candidate"], scene.K)
        if state["valid"]:
            ax.scatter(state["centers_xy"][:, 0], state["centers_xy"][:, 1],
                       marker="+", c=BLACK, s=30, linewidths=0.9, zorder=4)
            ax.scatter(state["corners_xy"][:, 0], state["corners_xy"][:, 1],
                       marker="x", c=GRAY, s=28, linewidths=0.8, zorder=4)
        set_common_view(ax, low, high)
        ax.set_title(f"Prediction only (rank {item['candidate']['rank']})\n"
                     f"worst-matched predicted facelet {pid}", fontsize=11)

        ax = axes[row, 2]
        draw_all(ax, gt_render, BLUE, "-", 0.66, 1.05)
        draw_all(ax, pred_render, ORANGE, "--", 0.78, 1.15)
        draw_highlight(ax, gt_render, gid, BLUE, alpha=0.23)
        draw_highlight(ax, pred_render, pid, ORANGE, hatch="///", alpha=0.20)
        set_common_view(ax, low, high)
        ax.set_title(f"Overlay\nminimum facelet IoU = {pair['iou']:.3f}", fontsize=11)

        ax = axes[row, 3]
        draw_highlight(ax, gt_render, gid, BLUE, alpha=0.32, zorder=2)
        draw_highlight(ax, pred_render, pid, ORANGE, hatch="///", alpha=0.30, zorder=3)
        local = polygons(gt_render, gid) + polygons(pred_render, pid)
        loc = np.vstack(local)
        l0, l1 = loc.min(axis=0), loc.max(axis=0)
        set_common_view(ax, l0, l1)
        ax.set_title(f"Worst facelet pair enlarged\nIoU {pair['iou']:.3f} < required >0.750", fontsize=11)

        gt_axis = scene.axis or "static"
        pred = item["candidate"]
        row_label = "L / LF (same candidate)" if row == 0 else "LM / J (same candidate)"
        axes[row, 0].text(-0.16, 0.5, row_label, transform=axes[row, 0].transAxes,
                          rotation=90, ha="right", va="center", fontsize=12,
                          fontweight="bold", color=BLACK)
        axes[row, 2].set_xlabel(
            f"GT: {gt_axis} ({scene.theta1_deg:.3f}°, {scene.theta2_deg:.3f}°)\n"
            f"Prediction: {pred['axis']} ({pred['theta1_deg']:.3f}°, {pred['theta2_deg']:.3f}°); "
            f"observed {len(centers)+len(vertices)}, GT-visible "
            f"{int(scene.gt_visible_center_mask.sum()+scene.gt_visible_corner_mask.sum())}",
            fontsize=8.5, labelpad=5,
        )
        records.append({
            "groups": row_label, "frame": item["key"], "candidate_rank": pred["rank"],
            "candidate_id": pred["candidate_id"], "gt_axis": gt_axis,
            "gt_theta1_deg": scene.theta1_deg, "gt_theta2_deg": scene.theta2_deg,
            "pred_axis": pred["axis"], "pred_theta1_deg": pred["theta1_deg"],
            "pred_theta2_deg": pred["theta2_deg"], "min_iou": pair["iou"],
            "worst_gt_facelet": gid, "worst_pred_facelet": pid,
        })

    fig.legend(handles=[
        Line2D([0], [0], color=BLUE, lw=1.8, label="GT facelet boundaries / fill"),
        Line2D([0], [0], color=ORANGE, lw=1.8, ls="--", label="Predicted facelet boundaries / hatched fill"),
        Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor=GREEN,
               lw=0, label="Observed center"),
        Line2D([0], [0], marker="^", markerfacecolor="none", markeredgecolor=PURPLE,
               lw=0, label="Observed vertex"),
    ], loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(png, dpi=220, metadata={"Title": "Scene 0103 GT versus prediction"})
    fig.savefig(svg, metadata={"Title": "Scene 0103 GT versus prediction"})
    plt.close(fig)
    with Image.open(png) as raster:
        raster.convert("RGB").save(png, dpi=(220, 220))

    (out / "scene0103_details.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "alt_text.md").write_text(
        "Two rows compare scene 0103. The upper row covers the identical L and LF "
        "candidate; the lower row covers the identical LM and joint-error candidate. "
        "Columns show GT alone, prediction alone, an overlay, and an enlarged view of "
        "the lowest-IoU facelet pair. Although the global outlines and keypoints nearly "
        "coincide, the enlarged facelet has IoU below the strict 0.75 requirement.\n",
        encoding="utf-8")
    print(json.dumps({"png": str(png), "svg": str(svg), "details": records}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
