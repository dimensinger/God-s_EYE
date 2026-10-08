"""Three-panel audit chart from the unedited v0.6.1 CSV files."""
from __future__ import annotations
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "artifacts/061"


def main():
    timing = list(csv.DictReader((OUT/"timing20.csv").open(encoding="utf-8")))
    profile = list(csv.DictReader((OUT/"profile.csv").open(encoding="utf-8")))
    if len(timing) != 60 or not profile:
        raise ValueError("Need all three fixed20 timing rounds and a diagnostic profile")
    stages = ("total_ms", "select_ms", "adjust_ms")
    colors = ("#006EAF", "#D55E00", "#007A5E")
    p95 = {stage:[float(np.percentile([float(r[stage]) for r in timing if int(r["run"])==run],95))
                  for run in (1,2,3)] for stage in stages}
    labels = [r["function"] for r in profile]
    top = sorted(range(len(labels)), key=lambda i: float(profile[i]["exclusive_instrumented_ms"]), reverse=True)[:8]
    top_calls = sorted(range(len(labels)), key=lambda i: int(profile[i]["calls"]), reverse=True)[:8]
    with plt.rc_context({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"svg.fonttype":"none"}):
        fig, axes = plt.subplots(1,3,figsize=(13.5,4.8),layout="constrained")
        x=np.arange(3)
        for stage,color in zip(stages,colors):
            axes[0].plot(x,p95[stage],marker="o",linewidth=1.8,color=color,label=stage.replace("_ms",""))
        axes[0].set(xticks=x,xticklabels=("Round 1","Round 2","Round 3"),ylabel="p95 per frame (ms)",
                    title="20 frames, warm CPU; each line separate")
        axes[0].set_ylim(bottom=0)
        axes[0].legend(frameon=False)
        axes[0].grid(axis="y",alpha=.2)
        y=np.arange(len(top))
        axes[1].barh(y,[float(profile[i]["exclusive_instrumented_ms"])/20 for i in top],color="#006EAF")
        axes[1].set(yticks=y,yticklabels=[labels[i] for i in top],xlabel="diagnostic ms / frame",title="Instrumented self time; top 8")
        axes[1].invert_yaxis();axes[1].grid(axis="x",alpha=.2)
        y=np.arange(len(top_calls))
        axes[2].barh(y,[int(profile[i]["calls"])/20 for i in top_calls],color="#007A5E")
        axes[2].set(yticks=y,yticklabels=[labels[i] for i in top_calls],xlabel="calls / frame",title="Function calls; top 8")
        axes[2].invert_yaxis();axes[2].grid(axis="x",alpha=.2)
        fig.suptitle("v0.6.1 R1 CPU reference: timing and repeated work")
        fig.savefig(OUT/"timing_and_calls.png",dpi=180,facecolor="white")
        fig.savefig(OUT/"timing_and_calls.pdf",facecolor="white")
        plt.close(fig)
    (OUT/"figure_manifest.json").write_text(json.dumps({
        "source_data":["timing20.csv","profile.csv"],
        "transformations":["p95 within each of three 20-frame rounds; no frames excluded",
                           "profile self time divided by 20 frames; trace overhead is present",
                           "profile calls divided by 20 frames; top 8 chosen by displayed metric"],
        "missing_data":"none", "uncertainty":"none; each formal p95 uses 20 frames",
        "audience":"project engineering review, provisional figure"},indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
