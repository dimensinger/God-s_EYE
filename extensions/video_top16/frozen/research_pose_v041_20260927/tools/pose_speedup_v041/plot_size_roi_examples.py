"""Show image-scale examples from the 500-frame f2400 geometry experiment.

The source has no RGB frames. Every drawn facelet is a direct GT projection;
detector boxes and points come from the corresponding observation records.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent / "handoff_20260910" / "rubiks-cube-perception"
sys.path.insert(0, str(REPO))
from core.metrics.facelet_geometry import build_facelet_geometry, render_facelet_regions  # noqa: E402

DATA = ROOT / "inputs" / "size_matched500_d5_20_57mm_f2400"
OUT = ROOT / "artifacts" / "pose_speedup_v041" / "20260927_size_roi_examples"
EXAMPLE_IDS = (71, 150, 278, 98, 105, 261)


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def render(scene: dict):
    geometry = build_facelet_geometry(
        scene["physical_to_slot"],
        active_axis=scene["axis"],
        positive_layer_angle_deg=scene["theta1_deg"],
        negative_layer_angle_deg=scene["theta2_deg"],
    )
    result = render_facelet_regions(
        geometry,
        camera_matrix=np.asarray(scene["K"], dtype=float),
        rotation_model_to_camera=cv2.Rodrigues(np.asarray(scene["rvec_gt"], dtype=float))[0],
        translation_model_to_camera=np.asarray(scene["tvec_gt"], dtype=float),
        image_size=(scene["width"], scene["height"]),
    )
    if result.status.value != "OK":
        raise RuntimeError(result.message)
    return result


def draw_geometry(ax, result):
    for physical_id in result.visible_physical_ids:
        region = result.regions_by_physical_id[physical_id]
        for poly in region.polygons_xy:
            ax.add_patch(Polygon(poly, closed=True, facecolor="#DCEBF5",
                                 edgecolor="#005B89", linewidth=0.65,
                                 alpha=0.85, zorder=2))


def rect(ax, xyxy, *, color, linestyle, linewidth, zorder):
    x0, y0, x1, y1 = map(float, xyxy)
    ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0,
                           fill=False, edgecolor=color, linestyle=linestyle,
                           linewidth=linewidth, zorder=zorder))


def draw_panel(ax, scene, obs, result, *, crop):
    draw_geometry(ax, result)
    bx, by, bw, bh = scene["cube_bbox"]
    true_box = (bx, by, bx+bw, by+bh)
    detector_box = obs["observed_rois"][0]["box_xyxy"]
    roi = obs["observed_roi_xyxy"]
    rect(ax, true_box, color="#202020", linestyle=":", linewidth=1.3, zorder=4)
    rect(ax, detector_box, color="#D35400", linestyle="--", linewidth=1.4, zorder=5)
    if crop:
        for xy in obs["vertices_xy"]:
            ax.plot(*xy, marker="^", markersize=3.5, markerfacecolor="#E69F00",
                    markeredgecolor="#633A00", markeredgewidth=0.5, zorder=8)
        for xy in obs["centers_xy"]:
            ax.plot(*xy, marker="o", markersize=3.5, markerfacecolor="#009E73",
                    markeredgecolor="#004D3A", markeredgewidth=0.5, zorder=8)
        ax.set_xlim(roi[0], roi[2])
        ax.set_ylim(roi[3], roi[1])
    else:
        rect(ax, roi, color="#8A2BE2", linestyle="-", linewidth=1.9, zorder=7)
        ax.set_xlim(0, scene["width"])
        ax.set_ylim(scene["height"], 0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#FAFAFA")
    ax.tick_params(labelsize=7)
    ax.grid(False)


def main() -> None:
    gt = read_rows(DATA / "hidden_gt.jsonl")
    obs = read_rows(DATA / "observations.jsonl")
    assert len(gt) == len(obs) == 500
    assert all(a["frame_key"] == b["frame_key"] for a, b in zip(gt, obs))
    distance = np.asarray([np.linalg.norm(x["scene"]["tvec_gt"])/3 for x in gt])
    short = np.asarray([min(x["scene"]["cube_bbox"][2:]) for x in gt])

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "selected_frames.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "frame_index", "frame_key",
            "distance_cube_sides", "distance_m", "gt_bbox_short_px", "gt_bbox_xywh",
            "detector_bbox_xyxy", "roi_xyxy"])
        writer.writeheader()
        for label, i in zip("ABCDEF", EXAMPLE_IDS):
            scene, observed = gt[i]["scene"], obs[i]
            writer.writerow({"label": label, "frame_index": i, "frame_key": gt[i]["frame_key"],
                "distance_cube_sides": distance[i], "distance_m": distance[i]*.057,
                "gt_bbox_short_px": short[i], "gt_bbox_xywh": scene["cube_bbox"],
                "detector_bbox_xyxy": observed["observed_rois"][0]["box_xyxy"],
                "roi_xyxy": observed["observed_roi_xyxy"]})

    with plt.rc_context({"font.size": 9, "axes.titlesize": 10,
                         "figure.facecolor": "white", "savefig.facecolor": "white"}):
        fig = plt.figure(figsize=(18, 15), layout="constrained")
        gs = fig.add_gridspec(5, 4, height_ratios=(1.2, 1, 1, 1, .17))
        scatter = fig.add_subplot(gs[0, :])
        scatter.scatter(distance, short, s=11, c="#A8B4BD", alpha=.6,
                        edgecolors="none", label="All 500 frames")
        for label, i in zip("ABCDEF", EXAMPLE_IDS):
            scatter.scatter(distance[i], short[i], s=54, facecolor="#D35400",
                            edgecolor="black", linewidth=.7, zorder=3)
            scatter.annotate(label, (distance[i], short[i]), xytext=(5, 5),
                             textcoords="offset points", fontsize=10, weight="bold")
        scatter.set(xlim=(5, 20), ylim=(110, 815),
                    xlabel="Camera-to-cube distance (cube side lengths; 1 side = 57 mm)",
                    ylabel="GT cube-box shorter side (pixels)",
                    title="Larger projected cubes are usually closer; orientation also changes the box")
        scatter.grid(True, alpha=.18)
        scatter.text(.99, .96, f"Pearson r = {np.corrcoef(distance, short)[0,1]:.3f}",
                     transform=scatter.transAxes, ha="right", va="top", fontsize=10,
                     bbox={"facecolor": "white", "edgecolor": "#CCCCCC", "pad": 4})

        for k, (label, i) in enumerate(zip("ABCDEF", EXAMPLE_IDS)):
            row, col = 1 + k // 2, 2 * (k % 2)
            full = fig.add_subplot(gs[row, col])
            zoom = fig.add_subplot(gs[row, col+1])
            scene, observed = gt[i]["scene"], obs[i]
            result = render(scene)
            draw_panel(full, scene, observed, result, crop=False)
            draw_panel(zoom, scene, observed, result, crop=True)
            full.set_title(f"{label}  frame {i:04d}  |  {distance[i]:.2f} sides  |  box {short[i]:.0f} px\nFull 1280 x 720 frame")
            zoom.set_title("Corresponding ROI crop (zoomed)")
            if row == 3:
                full.set_xlabel("Image x (px)")
                zoom.set_xlabel("Image x (px)")
            if col == 0:
                full.set_ylabel("Image y (px)")
            if col == 2:
                full.set_ylabel("Image y (px)")

        handles = [
            Line2D([0], [0], color="#005B89", linewidth=2, label="Visible GT framework"),
            Line2D([0], [0], color="#202020", linestyle=":", linewidth=2, label="GT tight box"),
            Line2D([0], [0], color="#D35400", linestyle="--", linewidth=2, label="Detected box"),
            Line2D([0], [0], color="#8A2BE2", linewidth=2, label="ROI shown at right"),
            Line2D([0], [0], marker="^", linestyle="none", color="#E69F00", label="Observed vertices (ROI)"),
            Line2D([0], [0], marker="o", linestyle="none", color="#009E73", label="Observed centers (ROI)"),
        ]
        legend_ax = fig.add_subplot(gs[4, :])
        legend_ax.axis("off")
        legend_ax.legend(handles=handles, loc="center", ncol=3, frameon=False,
                         fontsize=10)
        fig.suptitle("Six examples from the synthetic 500-frame set (f = 2400 px; no RGB source images)",
                     fontsize=15, weight="bold")
        out = OUT / "cube_size_framework_and_roi.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)

    (OUT / "figure_notes.json").write_text(json.dumps({
        "source_gt": str(DATA / "hidden_gt.jsonl"),
        "source_observations": str(DATA / "observations.jsonl"),
        "selection": "five approximate size quantiles plus a similar-distance comparison; fixed IDs 71,150,278,98,105,261",
        "frame_ids": list(EXAMPLE_IDS),
        "distance_vs_short_side_pearson_r": float(np.corrcoef(distance, short)[0,1]),
        "drawing": "visible GT facelet polygons from exact camera projection; detected bbox, ROI, and observed points from the observation record",
        "image_background": "blank; the simulator stores geometry and observations but no RGB frames",
    }, indent=2), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
