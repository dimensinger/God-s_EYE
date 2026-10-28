"""Truthful static figures from existing v0.7 development records only."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import WORK
from .phase075 import _frame_lists, _source_path, read_json, write_json
from .phase076 import ART, timing_rows

FIG = ART / "figures"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    png = FIG / f"{name}.png"
    pdf = FIG / f"{name}.pdf"
    fig.savefig(png, dpi=180, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return [str(png), str(pdf)]


def _quality_speed(comparison, selected):
    budget_file = WORK / "artifacts/073/budget_matrix.json"
    if budget_file.is_file():
        budget = read_json(budget_file)
        reference_rounds = budget["variants"][0]["reference_round_p95_ms"]
        records = [dict(name="R_full", top16=comparison["baseline"]["top16"],
                        p95=reference_rounds)]
        records += [dict(name=r["name"], top16=r["top16"],
                         p95=r["round_p95_ms"]) for r in budget["variants"]]
    else:
        baseline = comparison["baseline"]
        records = [dict(name="R_full", top16=baseline["top16"],
                        p95=baseline["p95_ms_by_round"])]
        records += [dict(name=r["name"], top16=r["top16"],
                         p95=r["p95_ms_by_round"])
                    for r in comparison.get("candidates", [])]
    if not records:
        raise RuntimeError("No recorded configurations")
    fig, ax = plt.subplots(figsize=(8.5, 5.3), layout="constrained")
    for item in records:
        x = float(np.median(item["p95"]))
        y = item["top16"] / 200
        focus = item["name"] == selected
        ax.scatter(x, y, s=95 if focus else 50, marker="D" if focus else "o",
                   facecolors=ORANGE if focus else BLUE, edgecolors="black",
                   linewidths=.7, zorder=3)
        offsets = {"M4": (-28, 10), "M2": (5, -18), "M6": (7, 9)}
        ax.annotate(item["name"], (x, y), xytext=offsets.get(item["name"], (6, 5)),
                    textcoords="offset points", fontsize=8)
    ax.axhline(.75, color="#555555", ls=":", label="75% threshold")
    ax.axvline(100, color=GREEN, ls="--", label="100 ms target")
    ax.axvline(180, color="#777777", ls="--", label="180 ms interim")
    ax.set(xlabel="Whole-frame CPU p95, median of three fixed-20 rounds (ms)",
           ylabel="Top-16 success on fixed VAL200", ylim=(0, 1),
           title="Accuracy and speed on the same 200 development frames")
    ax.set_xlim(left=0)
    ax.legend(frameon=False, loc="lower left")
    with (FIG / "quality_speed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("name", "top16", "frames", "p95_median_ms",
                                                       "p95_round1_ms", "p95_round2_ms", "p95_round3_ms"))
        writer.writeheader()
        for r in records:
            writer.writerow(dict(name=r["name"], top16=r["top16"], frames=200,
                                 p95_median_ms=np.median(r["p95"]),
                                 **{f"p95_round{i}_ms": v for i, v in enumerate(r["p95"], 1)}))
    return _save(fig, "01_quality_speed")


def _paired_time(source, selected):
    records, fixed20 = timing_rows(source, selected)
    if selected == "R_full":
        fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
        for run in (1, 2, 3):
            y = [float(records["R_full", run, i]["total_ms"]) for i in fixed20]
            ax.plot(range(1, 21), y, marker="o", ms=3, lw=1,
                    label=f"Run {run}")
        ax.set(xlabel="Fixed timing frame (1–20)", ylabel="Whole-frame time (ms)",
               title="Reference timing: 20 frames × 3 runs")
        ax.legend(frameon=False)
    else:
        old = [float(records["R_full", run, i]["total_ms"])
               for run in (1, 2, 3) for i in fixed20]
        new = [float(records[selected, run, i]["total_ms"])
               for run in (1, 2, 3) for i in fixed20]
        fig, ax = plt.subplots(figsize=(6.7, 6.0), layout="constrained")
        ax.scatter(old, new, s=26, alpha=.75, color=ORANGE, edgecolors="black",
                   linewidths=.3)
        high = max(old + new) * 1.04
        ax.plot([0, high], [0, high], color="#555555", ls="--", label="Equal time")
        ax.set(xlim=(0, high), ylim=(0, high), aspect="equal",
               xlabel="R_full whole-frame time (ms)",
               ylabel=f"{selected} whole-frame time (ms)",
               title="Same 20 frames, three paired runs")
        ax.legend(frameon=False)
    with (FIG / "paired_time.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("run", "frame_index", "frame_key",
                             "R_full_total_ms", "selected_total_ms"))
        writer.writeheader()
        for run in (1, 2, 3):
            for i in fixed20:
                old = records["R_full", run, i]
                new = records[selected, run, i]
                writer.writerow(dict(run=run, frame_index=i, frame_key=old["frame_key"],
                    R_full_total_ms=old["total_ms"], selected_total_ms=new["total_ms"]))
    return _save(fig, "02_paired_time")


def _diagnosis():
    source = WORK / "artifacts/072/decision_073_074.json"
    if not source.is_file():
        return [], "072 diagnosis unavailable"
    decision = read_json(source)
    counts = decision.get("cause_counts", {})
    if not counts:
        return [], "072 has no cause counts"
    names = list(counts)
    values = [int(counts[n]) for n in names]
    fig, ax = plt.subplots(figsize=(9.0, 4.6), layout="constrained")
    bars = ax.barh(range(len(names)), values, color=BLUE, edgecolor="black", lw=.4)
    for bar, count in zip(bars, values):
        ax.text(count + .05, bar.get_y()+bar.get_height()/2, str(count), va="center")
    ax.set(yticks=range(len(names)), yticklabels=[n.replace("_", " ") for n in names],
           xlabel="Number of diagnosed frames (categories may overlap)",
           title=f"Reasons in {len(decision.get('selected_frame_keys', []))} selected examples")
    ax.set_xlim(0, max(values) + 1.8)
    with (FIG / "diagnosis_counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("reason", "count", "diagnosed_frames"))
        for name, value in zip(names, values):
            writer.writerow((name, value, len(decision.get("selected_frame_keys", []))))
    return _save(fig, "03_diagnosis_counts"), None


def _groups(groups):
    if not groups:
        return []
    labels = list(groups)
    base = [groups[n]["baseline"] / groups[n]["n"] if groups[n]["n"] else np.nan
            for n in labels]
    selected = [groups[n]["selected"] / groups[n]["n"] if groups[n]["n"] else np.nan
                for n in labels]
    fig, ax = plt.subplots(figsize=(10, 5.0), layout="constrained")
    xs = np.arange(len(labels))
    ax.bar(xs - .18, base, width=.36, color=BLUE, label="R_full")
    ax.bar(xs + .18, selected, width=.36, color=ORANGE, label="Selected")
    ax.set(xticks=xs, xticklabels=[n.replace("_", " ") for n in labels],
           ylabel="Top-16 success fraction within subgroup", ylim=(0, 1.06),
           title="Existing VAL200 subgroups (categories overlap)")
    for x, name in zip(xs, labels):
        ax.text(x, 1.025, f"n={groups[name]['n']}", ha="center", va="bottom", fontsize=8)
    ax.tick_params(axis="x", labelrotation=25)
    ax.legend(frameon=False)
    with (FIG / "subgroups.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group", "n", "R_full_success", "selected_success"))
        for name in labels:
            row = groups[name]
            writer.writerow((name, row["n"], row["baseline"], row["selected"]))
    return _save(fig, "04_subgroups")


def plots():
    accepted = read_json(ART / "acceptance.json")
    comparison = read_json(WORK / "artifacts/075/comparison.json")
    selected = accepted["selected"]
    FIG.mkdir(parents=True, exist_ok=True)
    chosen = next((r for r in comparison.get("candidates", []) if r["name"] == selected),
                  comparison["baseline"])
    with mpl.rc_context({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42}):
        output = _quality_speed(comparison, selected)
        output += _paired_time(chosen["timing_source"], selected)
        diagnosed, reason = _diagnosis()
        output += diagnosed
        output += _groups(accepted.get("groups", {}))
    old_images = [str(p) for p in sorted((WORK / "artifacts/072/figures").glob("*.png"))]
    manifest = dict(dataset="val200", frames=200, timing_n_per_round=20,
        timing_rounds=3, figure_files=output, evidence_tables=[
            str(FIG / "quality_speed.csv"), str(FIG / "paired_time.csv"),
            str(FIG / "diagnosis_counts.csv") if diagnosed else None,
            str(FIG / "subgroups.csv") if accepted.get("groups") else None],
        previous_diagnostics=old_images, missing_diagnosis=reason,
        sources=[str(WORK / "artifacts/075/comparison.json"),
                 str(WORK / "artifacts/073/budget_matrix.json"),
                 str(_source_path(chosen["timing_source"])),
                 str(WORK / "artifacts/072/decision_073_074.json")],
        transformations="VAL200 successes / 200; per-round p95 from fixed 20; no new scoring",
        description="Accuracy versus whole-frame time, paired-frame timing, and selected failure causes."
        )
    write_json(FIG / "manifest.json", manifest)
    return manifest
