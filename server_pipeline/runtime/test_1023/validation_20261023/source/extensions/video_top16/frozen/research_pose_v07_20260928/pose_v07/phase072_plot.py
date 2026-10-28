"""Source-backed diagnostic figures for the selected v0.7.2 frames."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .common import WORK, dataset_rows, read_jsonl

ART = WORK / "artifacts/072"
FIG = ART / "figures"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#6D4C9C"


def _save(fig, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.png", dpi=170, facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", facecolor="white")
    plt.close(fig)


def _regions(ax, rendering, color: str, style: str = "-", width: float = .8) -> None:
    for region in rendering.regions_by_physical_id.values():
        for polygon in region.polygons_xy:
            xy = np.asarray(polygon)
            if len(xy) >= 3:
                ax.plot(*np.vstack((xy, xy[0])).T, color=color,
                        linestyle=style, linewidth=width)


def _observed(ax, observation: dict) -> None:
    roi = observation["observed_rois"][0]
    for kind, marker, color in (("vertex", "^", PURPLE),
                                ("center", "o", GREEN)):
        points = roi.get("points", {}).get(kind, [])
        if points:
            xy = np.asarray([point["xy_full"] for point in points], float)
            ax.scatter(xy[:, 0], xy[:, 1], marker=marker, s=48,
                       facecolors="none", edgecolors=color,
                       linewidths=1.4, label=f"Observed {kind}", zorder=5)


def _candidate_for_stage(detail: dict, stage: str, final: list[dict] | None = None):
    if final is not None:
        if not final:
            return None, None
        item = final[0]
        return item, dict(rank=1)
    rows = [row for row in detail["candidate_judgments"]
            if row["stage"] == stage]
    if not rows:
        return None, None
    # GT-based choice is for the diagnostic picture only.  It never changes
    # the online ranking or the reported Top-16 pass count.
    row = max(rows, key=lambda r: (bool(r["pass_all"]),
                                   bool(r.get("bbox_pass")),
                                   float(r.get("min_coverage") or -1),
                                   -(r.get("rank") or 100000)))
    from tools.pose_speedup_v041.refine import candidate
    return candidate(row["q"]), row


def _facelet_panel(ax, scene, item: dict | None, title: str,
                   judgment: dict | None, observation: dict,
                   bbox: list[float]) -> None:
    from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction

    _regions(ax, scene.gt_render, BLUE, "-", .8)
    if item is not None:
        try:
            _, prediction = render_prediction(scene, item, scale=1)
            _regions(ax, prediction, ORANGE, "--", 1.)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            ax.text(.02, .04, f"Projection failed: {type(error).__name__}",
                    transform=ax.transAxes, color=ORANGE, fontsize=8)
    if judgment is not None and judgment.get("pairs"):
        worst = min(judgment["pairs"], key=lambda pair: pair["coverage"])
        region = scene.gt_render.regions_by_physical_id.get(worst["gt_id"])
        if region is not None:
            for polygon in region.polygons_xy:
                xy = np.asarray(polygon)
                if len(xy) >= 3:
                    ax.plot(*np.vstack((xy, xy[0])).T, color=PURPLE,
                            linewidth=2.1, linestyle="-")
    _observed(ax, observation)
    ax.set_xlim(bbox[0] - 20, bbox[0] + bbox[2] + 20)
    ax.set_ylim(bbox[1] + bbox[3] + 20, bbox[1] - 20)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Image x (px)")
    ax.set_ylabel("Image y (px)")
    if judgment is not None:
        difference = judgment.get("bbox_relative_difference")
        cover = judgment.get("min_coverage")
        suffix = (f"\nbbox area diff {difference:+.1%}" if difference is not None else "")
        suffix += (f" | min coverage {cover:.1%}" if cover is not None else " | coverage n/a")
        if judgment.get("pairs"):
            worst = min(judgment["pairs"], key=lambda pair: pair["coverage"])
            suffix += f" | worst GT facelet {worst['gt_id']}"
    else:
        suffix = ""
    ax.set_title(title + suffix, fontsize=9)


def detail_panels() -> list[str]:
    from tools.top64_uniform_error.generator_adapter import scene_from_gt

    observations, gt, _ = dataset_rows("val200")
    sources = {
        name: {int(row["frame_index"]): row for row in
               read_jsonl(WORK / "artifacts/071/quality/val200" / f"{name}.jsonl")}
        for name in ("R_full", "M_short")}
    detail_files = sorted((ART / "detail/val200").glob("*.json"))
    if not detail_files:
        raise RuntimeError("No detailed frame records")
    FIG.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG / f"detailed_{len(detail_files)}_frames.pdf"
    with PdfPages(pdf_path) as pages:
        for file in detail_files:
            detail = json.loads(file.read_text(encoding="utf-8"))
            i = detail["frame_index"]
            scene = scene_from_gt(gt[i]["scene"])
            bbox = gt[i]["scene"]["cube_bbox"]
            original, original_j = _candidate_for_stage(detail, "original_start")
            proposal, proposal_j = _candidate_for_stage(detail, "model_raw_proposal")
            r_full, _ = _candidate_for_stage(
                detail, "", sources["R_full"][i]["prediction"]["candidates"])
            m_short, _ = _candidate_for_stage(
                detail, "", sources["M_short"][i]["prediction"]["candidates"])
            fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
            _facelet_panel(axes[0, 0], scene, None, "GT and observed points", None,
                           observations[i], bbox)
            _facelet_panel(axes[0, 1], scene, original,
                           "Original start (GT-picked for picture)", original_j,
                           observations[i], bbox)
            _facelet_panel(axes[0, 2], scene, proposal,
                           "Raw model suggestion (GT-picked for picture)", proposal_j,
                           observations[i], bbox)
            score_full = sources["R_full"][i]["judgment"]["candidate_judgments"]
            score_short = sources["M_short"][i]["judgment"]["candidate_judgments"]
            _facelet_panel(axes[1, 0], scene, r_full, "R_full rank 1",
                           score_full[0] if score_full else None,
                           observations[i], bbox)
            _facelet_panel(axes[1, 1], scene, m_short, "M_short rank 1",
                           score_short[0] if score_short else None,
                           observations[i], bbox)
            axes[1, 2].axis("off")
            summary = (f"Frame {i:04d}\nR_full Top16: {detail['final_R_full_hit']}\n"
                       f"M_short Top16: {detail['final_M_short_hit']}\n"
                       f"Causes: {', '.join(detail['causes']) or 'none'}\n\n"
                       "Blue solid: GT facelets\nOrange dashed: candidate facelets\n"
                       "Hollow triangle/circle: observed vertex/center\n\n"
                       "GT-picked panels are explanatory only.\n"
                       "Rank-1 panels retain actual online order.")
            axes[1, 2].text(.02, .98, summary, transform=axes[1, 2].transAxes,
                            va="top", fontsize=11)
            fig.suptitle(f"v0.7.2 frame {i:04d}: same image scale across panels")
            pages.savefig(fig, facecolor="white")
            plt.close(fig)
    return [str(pdf_path)]


def summary_figures() -> list[str]:
    details = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted((ART / "detail/val200").glob("*.json"))]
    if not details:
        raise RuntimeError("No detailed records")
    stages = ("R_full", "R_short", "M_short", "M_full")
    x = np.arange(len(stages))
    pre = [sum(row["stages"][stage]["pre_first_hit"] for row in details)
           for stage in stages]
    retained = [sum(row["stages"][stage]["first_top16_hit"] for row in details)
                for stage in stages]
    with plt.rc_context({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.bar(x - .18, pre, .35, color=BLUE, label="Any correct before first Top-16")
        ax.bar(x + .18, retained, .35, color=ORANGE,
               label="Correct retained in first Top-16")
        ax.set_xticks(x, stages)
        ax.set(ylabel=f"Frames among selected {len(details)}", ylim=(0, len(details)),
               title="Candidate survival at first ranking")
        ax.legend(frameon=False)
        _save(fig, "01_candidate_survival")

        paired = []
        missing = 0
        for detail in details:
            rows = detail["candidate_judgments"]
            original = {r["parent_index"]: r for r in rows
                        if r["stage"] == "R_short:pre_first_top16" and
                        r["source"] == "refined"}
            model = {r["parent_index"]: r for r in rows
                     if r["stage"] == "M_short:pre_first_top16" and
                     r["source"] == "refined"}
            for parent in original.keys() & model.keys():
                old, new = original[parent], model[parent]
                if (old.get("min_coverage") is None or
                        new.get("min_coverage") is None):
                    missing += 1
                else:
                    paired.append((new["cost"] - old["cost"],
                                   new["min_coverage"] - old["min_coverage"]))
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        if paired:
            ax.scatter(*np.asarray(paired).T, s=18, alpha=.6, color=BLUE)
        ax.axhline(0, color="#555555", linestyle="--", linewidth=1)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
        ax.set(xlabel="Model minus no-model observation cost",
               ylabel="Model minus no-model minimum GT coverage",
               title="Same-parent refined states: score change versus geometry change")
        ax.text(.02, .02, f"n={len(paired)} paired with coverage; {missing} bbox failures/missing",
                transform=ax.transAxes, fontsize=9)
        _save(fig, "02_cost_and_coverage")

        with (ART / "failure_causes.csv").open(encoding="utf-8", newline="") as file:
            cause_rows = list(csv.DictReader(file))
        names = sorted({name for row in cause_rows for name in row["causes"].split(";") if name})
        counts = [sum(name in row["causes"].split(";") for row in cause_rows)
                  for name in names]
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ax.barh(names, counts, color=GREEN)
        ax.set(xlabel=f"Frames among selected {len(details)}",
               title="Evidence-based reasons; one frame may have multiple reasons")
        ax.set_xlim(left=0)
        _save(fig, "03_reason_counts")
    return [str(p) for p in sorted(FIG.glob("0[123]_*.png"))]


def plots() -> dict:
    images = summary_figures() + detail_panels()
    manifest = dict(audience="internal project diagnosis", publisher="none",
                    source_data=[str(ART / "traces.jsonl"),
                                 str(ART / "candidate_judgments.jsonl"),
                                 str(ART / "failure_causes.csv"),
                                 str(ART / "detail/val200")],
                    transforms=["No exclusions among preselected diagnostic frames",
                                "GT-picked display candidates are identified as such",
                                "All compared image panels use the GT bbox scale",
                                "No coverage is imputed where bbox fails"],
                    missing_data="Coverage not computed for bbox-failing candidates",
                    outputs=images)
    (FIG / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(plots(), ensure_ascii=False))
