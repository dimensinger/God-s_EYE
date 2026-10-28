"""Plot representative baseline pose restoration results for all disturbances.

The figure uses the frozen 128-scene development run.  Rows are selected by a
predeclared rule: a median successful frame, a failed frame nearest the GT in
keypoint projection, and the failed frame farthest from the GT.  Selection uses
GT only for offline visualization and never changes solver output.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/pose_joint_error_v1/20260922_run001"
GROUPS = ["C0", "L", "LF", "LM", "J_empirical_v1"]
GROUP_LABELS = {
    "C0": "No point error",
    "L": "Location error",
    "LF": "Location + extra points",
    "LM": "Location + missing points",
    "J_empirical_v1": "Joint empirical errors",
}
ROW_LABELS = ["Successful", "Closest failure", "Severe failure"]

# Okabe-Ito-on-white subset plus a dark purple.  Shape and line style duplicate
# every color distinction.
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#7A3E9D"
BLACK = "#111111"
GRAY = "#707070"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def by_key(path: Path) -> dict[str, dict]:
    return {row["frame_key"]: row for row in read_jsonl(path)}


def error_value(row: dict) -> float:
    value = row.get("gt_keypoint", {}).get("e_gt_top64")
    return float(value) if value is not None else float("inf")


def select_rows(rows: list[dict]) -> list[dict]:
    hits = sorted(
        (r for r in rows if r["state"] == "VERIFIED_HIT"),
        key=lambda r: (error_value(r), r["frame_key"]),
    )
    misses = sorted(
        (r for r in rows if r["state"] != "VERIFIED_HIT"),
        key=lambda r: (error_value(r), r["frame_key"]),
    )
    if not hits or not misses:
        raise RuntimeError("each condition must contain both hits and misses")
    return [hits[len(hits) // 2], misses[0], misses[-1]]


def chosen_candidate(judge: dict, prediction: dict) -> tuple[dict, str]:
    candidates = prediction.get("candidates", [])
    if not candidates:
        raise RuntimeError(f"no candidate for {judge['frame_key']}")
    if judge["state"] == "VERIFIED_HIT":
        for checked in judge["white_model"]["checked"]:
            if checked.get("score", {}).get("pass"):
                cid = checked["candidate_id"]
                return next(c for c in candidates if c["candidate_id"] == cid), "IoU-passing candidate"
    index = int(judge["gt_keypoint"]["best_candidate_index"])
    return candidates[index], "GT-nearest candidate in returned Top-16"


def region_polygons(rendered) -> list[np.ndarray]:
    polygons: list[np.ndarray] = []
    for region in rendered.regions_by_physical_id.values():
        for polygon in region.polygons_xy:
            arr = np.asarray(polygon, dtype=float)
            if len(arr) >= 3 and np.isfinite(arr).all():
                polygons.append(arr)
    return polygons


def draw_polygons(ax, polygons, color, linestyle, linewidth, alpha_fill=0.0, zorder=1):
    for poly in polygons:
        if alpha_fill:
            ax.fill(poly[:, 0], poly[:, 1], color=color, alpha=alpha_fill,
                    linewidth=0, zorder=zorder)
        closed = np.vstack([poly, poly[0]])
        ax.plot(closed[:, 0], closed[:, 1], color=color, linestyle=linestyle,
                linewidth=linewidth, alpha=0.9, zorder=zorder + 0.1)


def plot_panel(ax, judge, prediction, observation, gt_record):
    scene = scene_from_gt(gt_record["scene"])
    candidate, candidate_rule = chosen_candidate(judge, prediction)
    _, pred_render = render_prediction(scene, candidate, scale=1)
    gt_polys = region_polygons(scene.gt_render)
    pred_polys = region_polygons(pred_render) if pred_render is not None else []

    draw_polygons(ax, gt_polys, BLUE, "-", 1.05, alpha_fill=0.035, zorder=1)
    draw_polygons(ax, pred_polys, VERMILLION, "--", 1.2, alpha_fill=0.0, zorder=2)

    gt_centers = np.asarray(scene.centers_xy)[scene.gt_visible_center_mask]
    gt_vertices = np.asarray(scene.corners_xy)[scene.gt_visible_corner_mask]
    if len(gt_centers):
        ax.scatter(gt_centers[:, 0], gt_centers[:, 1], s=33, marker="+",
                   c=BLACK, linewidths=1.2, zorder=3)
    if len(gt_vertices):
        ax.scatter(gt_vertices[:, 0], gt_vertices[:, 1], s=33, marker="x",
                   c=GRAY, linewidths=1.0, zorder=3)

    centers = np.asarray(observation.get("centers_xy", []), dtype=float).reshape(-1, 2)
    vertices = np.asarray(observation.get("vertices_xy", []), dtype=float).reshape(-1, 2)
    if len(centers):
        ax.scatter(centers[:, 0], centers[:, 1], s=50, marker="o", facecolors="none",
                   edgecolors=GREEN, linewidths=1.7, zorder=4)
    if len(vertices):
        ax.scatter(vertices[:, 0], vertices[:, 1], s=53, marker="^", facecolors="none",
                   edgecolors=PURPLE, linewidths=1.5, zorder=4)

    roi = observation.get("observed_roi_xyxy")
    if roi is not None:
        x0, y0, x1, y1 = map(float, roi)
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False,
                               edgecolor=BLACK, linewidth=0.8, linestyle=":", zorder=0))

    coords = []
    coords.extend(gt_polys)
    coords.extend(pred_polys)
    if roi is not None:
        coords.append(np.asarray([[roi[0], roi[1]], [roi[2], roi[3]]], float))
    if len(centers): coords.append(centers)
    if len(vertices): coords.append(vertices)
    xy = np.vstack(coords)
    low, high = xy.min(axis=0), xy.max(axis=0)
    span = np.maximum(high-low, 30.0)
    pad = 0.08 * max(span)
    ax.set_xlim(low[0]-pad, high[0]+pad)
    ax.set_ylim(high[1]+pad, low[1]-pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])

    short_id = judge["frame_key"].split(":")[1]
    rank = candidate.get("rank", "?")
    observed_n = len(centers) + len(vertices)
    visible_n = int(scene.gt_visible_center_mask.sum() + scene.gt_visible_corner_mask.sum())
    egt = error_value(judge)
    ax.set_title(
        f"frame {short_id} | chosen rank {rank} | eGT={egt:.2f}px\n"
        f"observed {observed_n} / GT-visible {visible_n}",
        fontsize=8.2, pad=4,
    )
    return {
        "frame_key": judge["frame_key"], "state": judge["state"],
        "chosen_candidate_id": candidate["candidate_id"],
        "chosen_rank": rank, "candidate_selection": candidate_rule,
        "e_gt_top16_px": egt, "observed_points": observed_n,
        "gt_visible_points": visible_n,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        default=RUN / "figures/baseline_pose_restoration")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    png = out / "baseline_pose_restoration_all_disturbances.png"
    svg = out / "baseline_pose_restoration_all_disturbances.svg"
    if not args.force and (png.exists() or svg.exists()):
        parser.error("output exists; pass --force to replace this derived figure")
    out.mkdir(parents=True, exist_ok=True)

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#444444", "axes.linewidth": 0.8,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })

    all_data = {}
    hit_counts = []
    for group in GROUPS:
        base = RUN / "p3"
        judges = read_jsonl(base / f"judge_B0_{group}/rows.jsonl")
        all_data[group] = {
            "judges": judges,
            "selected": select_rows(judges),
            "pred": by_key(base / f"B0_{group}/predictions.jsonl"),
            "obs": by_key(RUN / f"p2/development/{group}/observations.jsonl"),
            "gt": by_key(RUN / f"p2/development/{group}/hidden_gt.jsonl"),
        }
        hit_counts.append(sum(r["state"] == "VERIFIED_HIT" for r in judges))

    fig = plt.figure(figsize=(23.5, 17.0), layout="constrained")
    gs = fig.add_gridspec(4, 5, height_ratios=[0.65, 1, 1, 1])
    summary_ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(GROUPS)); rates = np.asarray(hit_counts) / 128.0 * 100
    bars = summary_ax.bar(x, rates, color=BLUE, edgecolor=BLACK, linewidth=0.7)
    summary_ax.axhline(75, color=VERMILLION, linestyle="--", linewidth=1.5,
                       label="75% development reference")
    summary_ax.set_ylim(0, 105); summary_ax.set_ylabel("Verified Top-16 hit rate (%)")
    summary_ax.set_xticks(x, [GROUP_LABELS[g] for g in GROUPS])
    summary_ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    for bar, hit in zip(bars, hit_counts):
        summary_ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.5,
                        f"{hit}/128\n{hit/128:.1%}", ha="center", va="bottom", fontsize=9)
    summary_ax.legend(loc="lower left", frameon=False)
    summary_ax.set_title(
        "Baseline pose restoration under five point-observation conditions\n"
        "Development set; example selection is fixed by outcome and GT projection error",
        fontsize=15, fontweight="bold", pad=8,
    )

    records = []
    row_colors = [GREEN, "#B36B00", VERMILLION]
    for col, group in enumerate(GROUPS):
        for ridx, judge in enumerate(all_data[group]["selected"]):
            ax = fig.add_subplot(gs[ridx+1, col])
            key = judge["frame_key"]
            rec = plot_panel(ax, judge, all_data[group]["pred"][key],
                             all_data[group]["obs"][key], all_data[group]["gt"][key])
            rec.update({"condition": group, "condition_label": GROUP_LABELS[group],
                        "example_class": ROW_LABELS[ridx]})
            records.append(rec)
            if ridx == 0:
                ax.text(0.5, 1.20, GROUP_LABELS[group], transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=11, fontweight="bold")
            if col == 0:
                ax.text(-0.13, 0.5, ROW_LABELS[ridx], transform=ax.transAxes,
                        ha="right", va="center", rotation=90, fontsize=11,
                        fontweight="bold", color=row_colors[ridx])
            for spine in ax.spines.values():
                spine.set_color(row_colors[ridx]); spine.set_linewidth(1.2)

    handles = [
        Line2D([0], [0], color=BLUE, lw=1.6, label="GT facelet outline"),
        Line2D([0], [0], color=VERMILLION, lw=1.6, ls="--", label="Selected predicted pose"),
        Line2D([0], [0], color=GREEN, marker="o", markerfacecolor="none", lw=0,
               markersize=7, label="Observed center"),
        Line2D([0], [0], color=PURPLE, marker="^", markerfacecolor="none", lw=0,
               markersize=7, label="Observed vertex"),
        Line2D([0], [0], color=BLACK, marker="+", lw=0, markersize=7,
               label="GT-visible center/vertex (+/×)"),
        Line2D([0], [0], color=BLACK, lw=1, ls=":", label="Observed ROI"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False,
               fontsize=9)
    fig.savefig(png, dpi=200, metadata={"Title": "Baseline pose restoration examples"})
    fig.savefig(svg, metadata={"Title": "Baseline pose restoration examples"})
    plt.close(fig)
    # Matplotlib writes an opaque alpha channel for PNG.  Store explicit RGB so
    # the appearance cannot change when a viewer supplies another background.
    with Image.open(png) as raster:
        raster.convert("RGB").save(png, dpi=(200, 200))

    csv_path = out / "selected_examples.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    manifest = {
        "figure": png.name,
        "vector_figure": svg.name,
        "source_run": str(RUN.relative_to(ROOT)),
        "conditions": GROUPS,
        "unit_of_replication": "independent generated geometry",
        "development_frames_per_condition": 128,
        "selection": {
            "successful": "median eGT among VERIFIED_HIT frames; display the checked IoU-passing candidate",
            "closest_failure": "minimum eGT among non-VERIFIED frames",
            "severe_failure": "maximum eGT among non-VERIFIED frames",
        },
        "panel_crop": "automatic union of GT, prediction, observations, and ROI with 8% padding",
        "missing_data": "no frame was excluded; conditions each contained hits and failures",
        "note": "GT is used only for offline example selection and display, never solver inference.",
    }
    (out / "figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "alt_text.md").write_text(
        "A bar chart reports baseline Top-16 verified hit rates for no point error, "
        "location error, location plus extra points, location plus missing points, "
        "and joint empirical errors. Below it, a 3-by-5 grid shows a representative "
        "successful frame, the closest failed frame, and the most severely displaced "
        "failed frame for every condition. Blue solid facelet outlines are GT; orange "
        "dashed outlines are the selected returned pose. Hollow circles and triangles "
        "are observed centers and vertices. Failure severity is based on the best "
        "GT keypoint-projection error among the returned Top-16.\n",
        encoding="utf-8")
    print(json.dumps({"png": str(png), "svg": str(svg), "examples": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
