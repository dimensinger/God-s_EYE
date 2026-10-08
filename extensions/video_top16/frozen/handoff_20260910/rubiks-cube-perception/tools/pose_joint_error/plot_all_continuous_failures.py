"""Draw every failed frame from the 512-frame continuous-area evaluation."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
from PIL import Image

from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.geometry_metric import candidate_geometry_state
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/pose_joint_error_v1/20260922_run001"
JUDGE = RUN / "p6/judge_continuous_iou_all16_v2"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#7A3E9D"
GRAY = "#777777"
BLACK = "#111111"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def polygons(rendered, physical_id: int | None = None) -> list[np.ndarray]:
    result = []
    for ident, region in rendered.regions_by_physical_id.items():
        if physical_id is not None and int(ident) != int(physical_id):
            continue
        for polygon in region.polygons_xy:
            array = np.asarray(polygon, dtype=np.float64)
            if len(array) >= 3 and np.isfinite(array).all():
                result.append(array)
    return result


def draw_all(ax, rendered, color, linestyle="-", alpha=0.8, linewidth=1.05):
    for polygon in polygons(rendered):
        closed = np.vstack((polygon, polygon[0]))
        ax.plot(
            closed[:, 0], closed[:, 1], color=color, linestyle=linestyle,
            linewidth=linewidth, alpha=alpha, zorder=2,
        )


def draw_highlight(ax, rendered, ident, color, hatch=None, alpha=0.28, zorder=3):
    if rendered is None or ident is None:
        return
    for polygon in polygons(rendered, int(ident)):
        ax.add_patch(
            Polygon(
                polygon, closed=True, facecolor=color, edgecolor=color,
                alpha=alpha, linewidth=1.8, hatch=hatch, zorder=zorder,
            )
        )


def set_view(ax, low, high):
    span = np.maximum(np.asarray(high) - np.asarray(low), 20.0)
    pad = max(span) * 0.08
    ax.set_xlim(low[0] - pad, high[0] + pad)
    ax.set_ylim(high[1] + pad, low[1] - pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def observed_points(observation):
    centers = np.asarray(observation.get("centers_xy", []), dtype=float).reshape(-1, 2)
    vertices = np.asarray(observation.get("vertices_xy", []), dtype=float).reshape(-1, 2)
    return centers, vertices


def draw_observed(ax, observation):
    centers, vertices = observed_points(observation)
    if len(centers):
        ax.scatter(
            centers[:, 0], centers[:, 1], s=52, marker="o", facecolors="none",
            edgecolors=GREEN, linewidths=1.6, zorder=5,
        )
    if len(vertices):
        ax.scatter(
            vertices[:, 0], vertices[:, 1], s=58, marker="^", facecolors="none",
            edgecolors=PURPLE, linewidths=1.5, zorder=5,
        )


def choose_best_failure(row: dict):
    if not row["candidates"]:
        return None
    return max(
        row["candidates"],
        key=lambda candidate: (
            -1.0 if candidate.get("min_iou") is None else float(candidate["min_iou"]),
            -int(candidate["rank"]),
        ),
    )


def make_figure(row, gt_record, observation, prediction, highlight_pair=None):
    scene = scene_from_gt(gt_record["scene"])
    gt_render = scene.gt_render
    best_score = choose_best_failure(row)
    candidate = None
    pred_render = None
    worst = None

    if best_score is not None:
        by_id = {item["candidate_id"]: item for item in prediction["candidates"]}
        candidate = by_id[best_score["candidate_id"]]
        _, pred_render = render_prediction(scene, candidate, scale=1)
        if best_score.get("pairs"):
            worst = min(best_score["pairs"], key=lambda pair: float(pair["iou"]))
        if highlight_pair is not None:
            worst = highlight_pair

    all_xy = polygons(gt_render)
    if pred_render is not None:
        all_xy += polygons(pred_render)
    centers, vertices = observed_points(observation)
    if len(centers):
        all_xy.append(centers)
    if len(vertices):
        all_xy.append(vertices)
    stacked = np.vstack(all_xy)
    low, high = stacked.min(axis=0), stacked.max(axis=0)

    fig, axes = plt.subplots(1, 4, figsize=(20, 6.1), layout="constrained")
    frame_number = row["frame_key"].split(":")[1]
    if candidate is None:
        detail = "no pose candidate was produced"
    else:
        detail = (
            f"best failed candidate: rank {candidate['rank']}; "
            f"minimum continuous facelet IoU = {best_score['min_iou']:.3f}"
        )
    fig.suptitle(
        f"Failed confirmation frame {frame_number}\n{detail}",
        fontsize=15, fontweight="bold",
    )

    gt_id = None if worst is None else worst["gt_id"]
    pred_id = None if worst is None else worst["pred_id"]

    ax = axes[0]
    draw_all(ax, gt_render, BLUE, "-", 0.87, 1.15)
    draw_highlight(ax, gt_render, gt_id, BLUE, alpha=0.34)
    gt_centers = np.asarray(scene.centers_xy)[scene.gt_visible_center_mask]
    gt_vertices = np.asarray(scene.corners_xy)[scene.gt_visible_corner_mask]
    if len(gt_centers):
        ax.scatter(gt_centers[:, 0], gt_centers[:, 1], marker="+", c=BLACK, s=38, zorder=5)
    if len(gt_vertices):
        ax.scatter(gt_vertices[:, 0], gt_vertices[:, 1], marker="x", c=GRAY, s=34, zorder=5)
    set_view(ax, low, high)
    ax.set_title(
        "GT only" if gt_id is None else f"GT only\nworst-matched GT facelet {gt_id}",
        fontsize=11,
    )

    ax = axes[1]
    if pred_render is None:
        ax.text(0.5, 0.52, "NO CANDIDATE", transform=ax.transAxes,
                ha="center", va="center", fontsize=17, fontweight="bold", color=ORANGE)
        ax.text(0.5, 0.43, "the solver returned an empty candidate list",
                transform=ax.transAxes, ha="center", va="center", fontsize=10)
    else:
        draw_all(ax, pred_render, ORANGE, "--", 0.9, 1.15)
        draw_highlight(ax, pred_render, pred_id, ORANGE, hatch="///", alpha=0.27)
        draw_observed(ax, observation)
        state = candidate_geometry_state(candidate, scene.K)
        if state["valid"]:
            ax.scatter(state["centers_xy"][:, 0], state["centers_xy"][:, 1],
                       marker="+", c=BLACK, s=30, linewidths=0.9, zorder=4)
            ax.scatter(state["corners_xy"][:, 0], state["corners_xy"][:, 1],
                       marker="x", c=GRAY, s=28, linewidths=0.8, zorder=4)
    set_view(ax, low, high)
    pred_title = "Prediction only\nno candidate"
    if candidate is not None:
        pred_title = f"Prediction only (rank {candidate['rank']})"
        if pred_id is not None:
            pred_title += f"\nworst-matched predicted facelet {pred_id}"
    ax.set_title(pred_title, fontsize=11)

    ax = axes[2]
    draw_all(ax, gt_render, BLUE, "-", 0.67, 1.05)
    if pred_render is not None:
        draw_all(ax, pred_render, ORANGE, "--", 0.8, 1.15)
        draw_highlight(ax, gt_render, gt_id, BLUE, alpha=0.23)
        draw_highlight(ax, pred_render, pred_id, ORANGE, hatch="///", alpha=0.20)
    set_view(ax, low, high)
    overlay_title = "Overlay\nno prediction available"
    if best_score is not None:
        overlay_title = f"Overlay\nminimum facelet IoU = {best_score['min_iou']:.3f}"
    ax.set_title(overlay_title, fontsize=11)

    ax = axes[3]
    if worst is None:
        ax.text(0.5, 0.5, "NO FACELET PAIR", transform=ax.transAxes,
                ha="center", va="center", fontsize=16, fontweight="bold", color=GRAY)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Worst facelet pair enlarged\nunavailable", fontsize=11)
    else:
        draw_highlight(ax, gt_render, gt_id, BLUE, alpha=0.34, zorder=2)
        draw_highlight(ax, pred_render, pred_id, ORANGE, hatch="///", alpha=0.31, zorder=3)
        local = polygons(gt_render, gt_id)
        if pred_id is not None:
            local += polygons(pred_render, pred_id)
        local_stacked = np.vstack(local)
        set_view(ax, local_stacked.min(axis=0), local_stacked.max(axis=0))
        relation = "< required >0.750"
        ax.set_title(
            f"Worst facelet pair enlarged\nIoU {worst['iou']:.3f} {relation}",
            fontsize=11,
        )

    gt_axis = scene.axis or "static"
    if candidate is None:
        footer = (
            f"GT: {gt_axis} ({scene.theta1_deg:.3f}°, {scene.theta2_deg:.3f}°); "
            f"observed points {len(centers) + len(vertices)}; candidates 0"
        )
    else:
        footer = (
            f"GT: {gt_axis} ({scene.theta1_deg:.3f}°, {scene.theta2_deg:.3f}°)    "
            f"Prediction: {candidate['axis']} ({candidate['theta1_deg']:.3f}°, "
            f"{candidate['theta2_deg']:.3f}°)    observed points "
            f"{len(centers) + len(vertices)}    candidates {row['candidate_count']}"
        )
    axes[2].set_xlabel(footer, fontsize=8.4, labelpad=6)

    fig.legend(
        handles=[
            Line2D([0], [0], color=BLUE, lw=1.8, label="GT facelet boundaries / fill"),
            Line2D([0], [0], color=ORANGE, lw=1.8, ls="--",
                   label="Predicted facelet boundaries / hatched fill"),
            Line2D([0], [0], marker="o", markerfacecolor="none", markeredgecolor=GREEN,
                   lw=0, label="Observed center"),
            Line2D([0], [0], marker="^", markerfacecolor="none", markeredgecolor=PURPLE,
                   lw=0, label="Observed vertex"),
        ],
        loc="outside lower center", ncol=4, frameon=False,
    )
    record = {
        "frame_key": row["frame_key"],
        "candidate_count": row["candidate_count"],
        "best_candidate_id": None if candidate is None else candidate["candidate_id"],
        "best_candidate_rank": None if candidate is None else int(candidate["rank"]),
        "minimum_iou": None if best_score is None else float(best_score["min_iou"]),
        "worst_gt_facelet": gt_id,
        "worst_pred_facelet": pred_id,
        "observed_point_count": int(len(centers) + len(vertices)),
    }
    return fig, record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path,
        default=RUN / "figures/continuous_top16_failures_v1",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = args.output_dir
    if output.exists() and any(output.iterdir()) and not args.force:
        parser.error("output directory is not empty; use --force to replace derived files")
    output.mkdir(parents=True, exist_ok=True)
    frames_dir = output / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        row for row in read_jsonl(JUDGE / "rows.jsonl")
        if not row["continuous_top16_hit"]
    ]
    if len(rows) != 84:
        raise ValueError(f"Expected 84 failed frames, found {len(rows)}")
    gt = {
        row["frame_key"]: row for row in read_jsonl(
            RUN / "p2/confirmation/J_empirical_v1/hidden_gt.jsonl"
        )
    }
    observations = {
        row["frame_key"]: row for row in read_jsonl(
            RUN / "p2/confirmation/J_empirical_v1/observations.jsonl"
        )
    }
    predictions = {
        row["frame_key"]: row for row in read_jsonl(
            RUN / "p6/solve_B0/predictions.jsonl"
        )
    }

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
    })

    records = []
    pdf_path = output / "all_84_failed_frames.pdf"
    with PdfPages(pdf_path, metadata={"Title": "All 84 failed confirmation frames"}) as pdf:
        for index, row in enumerate(rows, start=1):
            key = row["frame_key"]
            fig, record = make_figure(row, gt[key], observations[key], predictions[key])
            frame_number = key.split(":")[1]
            png_path = frames_dir / f"failure_{frame_number}.png"
            fig.savefig(
                png_path, dpi=180,
                metadata={"Title": f"Failed confirmation frame {frame_number}"},
            )
            pdf.savefig(fig)
            plt.close(fig)
            with Image.open(png_path) as image:
                image.convert("RGB").save(png_path, dpi=(180, 180))
            record["png"] = str(png_path.relative_to(output)).replace("\\", "/")
            records.append(record)
            print(json.dumps({"completed": index, "total": len(rows), "frame": frame_number}), flush=True)

    with (output / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / "manifest.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    html = [
        "<!doctype html><meta charset='utf-8'><title>84 failed frames</title>",
        "<style>body{font-family:sans-serif;margin:24px;background:#f5f5f5}",
        ".item{background:white;margin:0 0 24px;padding:12px;border:1px solid #ccc}",
        "img{width:100%;height:auto}h2{font-size:18px;margin:0 0 8px}</style>",
        "<h1>All 84 failed confirmation frames</h1>",
        "<p>Continuous projected polygon area; every retained facelet must have IoU &gt; 0.75.</p>",
    ]
    for record in records:
        label = record["frame_key"]
        score = "no candidate" if record["minimum_iou"] is None else f"best minimum IoU {record['minimum_iou']:.3f}"
        html.append(
            f"<div class='item'><h2>{label} — {score}</h2>"
            f"<img loading='lazy' src='{record['png']}' alt='{label}: GT, best prediction, overlay, worst facelet'></div>"
        )
    (output / "index.html").write_text("\n".join(html), encoding="utf-8")
    (output / "alt_text.md").write_text(
        "The collection contains 84 four-panel figures, one for every frame that failed "
        "the continuous-area Top-16 evaluation. Each page shows GT alone, the failed "
        "candidate with the highest minimum facelet IoU, a full-scene overlay, and the "
        "lowest-IoU facelet pair enlarged. Three pages explicitly show that no candidate "
        "was produced. Blue solid outlines denote GT; orange dashed and hatched outlines "
        "denote prediction; observed centers and vertices are hollow green circles and "
        "purple triangles.\n",
        encoding="utf-8",
    )
    print(json.dumps({"frames": len(records), "pdf": str(pdf_path), "output": str(output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
