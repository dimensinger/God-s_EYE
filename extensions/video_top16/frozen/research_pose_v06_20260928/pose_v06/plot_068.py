"""Honest general-purpose v0.6.8 figures from saved per-frame records."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .run_068 import OUT, read_holdout


FIG = OUT / "figures"
BLUE = "#0072B2"
ORANGE = "#D55E00"


def _save(fig, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.png", dpi=180, facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


def plots() -> dict:
    comparison = json.loads((OUT / "holdout_comparison.json").read_text(encoding="utf-8"))
    timing = json.loads((OUT / "holdout_timing.json").read_text(encoding="utf-8"))
    with (OUT / "holdout_latency_paired.csv").open(encoding="utf-8", newline="") as stream:
        latency = list(csv.DictReader(stream))
    if len(latency) != 1000:
        raise RuntimeError("Expected both variants for all 500 frames")
    by_variant = {name: {int(row["frame_index"]): row for row in latency if row["variant"] == name}
                  for name in ("v05", "v06")}
    if any(len(rows) != 500 for rows in by_variant.values()):
        raise RuntimeError("Frame timing records incomplete")
    with plt.rc_context({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42}):
        _composition(timing)
        _scatter(by_variant)
        _quality_speed(comparison, timing)
        _groups(comparison)
        _lost(comparison)
    manifest = {
        "audience": "internal project report", "publisher": "none",
        "source_data": [str(OUT / "holdout_latency_paired.csv"),
                        str(OUT / "holdout_quality_per_frame.csv"),
                        str(OUT / "holdout_comparison.json"),
                        str(OUT / "holdout_timing.json"),
                        str(OUT / "quality_rows"),
                        str(OUT.parent.parent / "inputs" / "holdout500_seed2026092868" / "hidden_gt.jsonl")],
        "transforms": ["p95 per variant or stage; stage p95 values are not added",
                       "per-frame paired scatter without exclusions",
                       "group rate=passed/all group frames; groups overlap except bbox bins"],
        "uncertainty": "Wilson 95% interval for each 500-frame proportion; paired bootstrap in comparison.json",
        "missing_or_excluded_frames": 0,
        "palette": {"v05": BLUE, "v06": ORANGE},
        "outputs": [str(path) for path in sorted(FIG.iterdir())]
    }
    (FIG / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _composition(timing: dict) -> None:
    stages = ["input_ms", "select_ms", "adjust_ms", "total_ms"]
    labels = ["Input", "Selection", "Adjustment", "Whole frame"]
    x = np.arange(len(stages), dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for offset, label, color in ((-.18, "v0.5 R1", BLUE), (.18, "v0.6", ORANGE)):
        key = "v05" if offset < 0 else "v06"
        values = [timing["variants"][key][stage]["p95"] for stage in stages]
        ax.bar(x + offset, values, .34, label=label, color=color)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Warm CPU p95 per frame (ms)")
    ax.set_ylim(bottom=0)
    ax.set_title("Independent 500 frames: time by stage")
    ax.legend(frameon=False)
    fig.text(.5, .01, "Each stage p95 is calculated separately; bars do not add to whole-frame p95.",
             ha="center", fontsize=9)
    _save(fig, "01_time_composition")


def _scatter(rows: dict) -> None:
    ids = range(500)
    x = np.asarray([float(rows["v05"][i]["total_ms"]) for i in ids])
    y = np.asarray([float(rows["v06"][i]["total_ms"]) for i in ids])
    mx = max(x.max(), y.max()) * 1.03
    fig, ax = plt.subplots(figsize=(7.5, 6.5), layout="constrained")
    ax.scatter(x, y, s=18, color=ORANGE, alpha=.55, edgecolors="none")
    ax.plot([0, mx], [0, mx], color="#555555", linestyle="--", label="Equal time")
    ax.axvline(np.percentile(x, 95), color=BLUE, linestyle=":", label="v0.5 p95")
    ax.axhline(np.percentile(y, 95), color=ORANGE, linestyle=":", label="v0.6 p95")
    ax.set(xlim=(0, mx), ylim=(0, mx), xlabel="v0.5 R1 time (ms)",
           ylabel="v0.6 time (ms)", title="Paired per-frame CPU time, all 500 frames")
    ax.legend(frameon=False)
    _save(fig, "02_paired_time_scatter")


def _quality_speed(comparison: dict, timing: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5), layout="constrained")
    for label, display, color, marker in (("v05", "v0.5 R1", BLUE, "o"),
                                          ("v06", "v0.6", ORANGE, "s")):
        p95 = timing["variants"][label]["total_ms"]["p95"]
        rate = comparison[label]["top16"] / 500
        low, high = comparison[label]["wilson95"]
        ax.errorbar([p95], [rate], yerr=[[rate-low], [high-rate]], fmt=marker,
                    markersize=9, capsize=4, color=color, label=f"{display}: {comparison[label]['top16']}/500")
        ax.annotate(display, (p95, rate), xytext=(6, 6), textcoords="offset points")
    ax.axvline(100, color="#555555", linestyle="--", linewidth=1, label="100 ms target")
    ax.set(xlim=(0, None), ylim=(0, 1), xlabel="Independent-set whole-frame CPU p95 (ms)",
           ylabel="Top-16 passed fraction", title="Quality and speed on the same independent set")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "03_quality_speed")


def _groups(comparison: dict) -> None:
    groups = comparison["groups"]
    names = list(groups)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for offset, label, color, key in ((-.18, "v0.5 R1", BLUE, "v05"),
                                      (.18, "v0.6", ORANGE, "v06")):
        rates = [groups[name][key] / groups[name]["n"] if groups[name]["n"] else np.nan
                 for name in names]
        ax.bar(x + offset, rates, .34, color=color, label=label)
    labels = [f"{name}\n(n={groups[name]['n']})" for name in names]
    ax.set_xticks(x, labels)
    ax.set(ylabel="Top-16 passed fraction", ylim=(0, 1),
           title="Independent set by difficulty group")
    ax.legend(frameon=False)
    ax.text(0, -.22, "Point-error groups can overlap; bbox-size groups do not.",
            transform=ax.transAxes, fontsize=9)
    _save(fig, "04_difficulty_groups")


def _lost(comparison: dict) -> None:
    from tools.top64_uniform_error.generator_adapter import scene_from_gt
    from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction
    obs, gt, _ = read_holdout()
    losses = comparison["lost"]
    path = FIG / "05_lost_success_diagnostics.pdf"
    FIG.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        if not losses:
            fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
            ax.text(.5, .5, "No v0.5 success was lost on the independent 500 frames.",
                    transform=ax.transAxes, ha="center", va="center", fontsize=14)
            ax.axis("off")
            pdf.savefig(fig)
            _save(fig, "05_lost_success_preview")
            return
        for start in range(0, len(losses), 6):
            batch = losses[start:start+6]
            fig, axes = plt.subplots(3, 2, figsize=(11, 13), layout="constrained")
            for ax, i in zip(axes.flat, batch):
                scene = scene_from_gt(gt[i]["scene"])
                row = json.loads((OUT / "quality_rows" / "v06" / f"{i:04d}.json").read_text(encoding="utf-8"))
                scores = row["judgment"]["candidate_judgments"]
                scores = sorted(scores, key=lambda s: (
                    bool(s.get("bbox_pass")),
                    float(s["min_coverage"]) if s.get("min_coverage") is not None else -1.,
                    -int(s["rank"])), reverse=True)
                ax.set_title(f"Frame {i:04d} | v0.5 passed, v0.6 failed | observed {sum(len(p) for roi in obs[i].get('observed_rois', []) for p in roi.get('points', {}).values())} points")
                for region in scene.gt_render.regions_by_physical_id.values():
                    for polygon in region.polygons_xy:
                        xy = np.asarray(polygon)
                        if len(xy) >= 3:
                            ax.plot(*np.vstack([xy, xy[0]]).T, color=BLUE, lw=.8)
                if scores:
                    selected = row["prediction"]["candidates"][int(scores[0]["rank"])-1]
                    try:
                        _, rendering = render_prediction(scene, selected, scale=1)
                    except (ValueError, RuntimeError) as error:
                        rendering = None
                        ax.text(.02, .09, f"Projection failed: {error}",
                                transform=ax.transAxes, fontsize=8, color=ORANGE)
                    if rendering is not None:
                        for region in rendering.regions_by_physical_id.values():
                            for polygon in region.polygons_xy:
                                xy = np.asarray(polygon)
                                if len(xy) >= 3:
                                    ax.plot(*np.vstack([xy, xy[0]]).T,
                                            color=ORANGE, lw=.9, ls="--")
                    ax.text(.02, .02, f"best rank {scores[0]['rank']} | bbox diff {scores[0].get('bbox_relative_difference')} | min cover {scores[0].get('min_coverage')}",
                            transform=ax.transAxes, fontsize=8, va="bottom")
                else:
                    ax.text(.5, .5, "No candidate", transform=ax.transAxes,
                            ha="center", va="center", color=ORANGE)
                box = gt[i]["scene"]["cube_bbox"]
                ax.set_xlim(box[0]-30, box[0]+box[2]+30)
                ax.set_ylim(box[1]+box[3]+30, box[1]-30)
                ax.set_aspect("equal", adjustable="box")
                ax.set_xlabel("Image x (px)")
                ax.set_ylabel("Image y (px)")
            for ax in axes.flat[len(batch):]:
                ax.axis("off")
            fig.suptitle("Blue solid: GT facelets; orange dashed: best failed v0.6 candidate",
                         fontsize=14)
            pdf.savefig(fig)
            if start == 0:
                _save(fig, "05_lost_success_preview")
            else:
                plt.close(fig)


if __name__ == "__main__":
    print(json.dumps(plots(), indent=2))
