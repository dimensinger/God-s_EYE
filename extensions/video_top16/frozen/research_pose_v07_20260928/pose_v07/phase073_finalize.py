"""Summarize the already scored VAL200 budgets and the fixed-20 timing runs.

This module never runs a predictor or evaluates a new pose.  It reads the
frozen 071 controls and completed 073 budget records, then writes the phase
073 decision artifacts consumed by phases 074 and 075.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .common import WORK, dataset_rows
from .phase073_budget import passes_threshold, rank_validation200

ART = WORK / "artifacts/073"
ART071 = WORK / "artifacts/071"


def save(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def timing_stats(path: Path, name: str, baseline: str = "R_full") -> dict:
    records = load_csv(path)
    expected = json.loads((ART071 / "timing20.json").read_text(encoding="utf-8"))
    ids = [int(i) for i in expected["indices"]]
    _, _, allowed = dataset_rows("val200")
    if len(ids) != 20 or len(set(ids)) != 20 or not set(ids) <= set(allowed):
        raise RuntimeError("Invalid frozen timing20 manifest")
    def collect(label: str) -> list[float]:
        output = []
        for run in (1, 2, 3):
            group = [row for row in records if row["variant"] == label
                     and int(row["run"]) == run]
            if sorted(int(row["frame_index"]) for row in group) != sorted(ids):
                raise RuntimeError(f"Incomplete timing: {path} {label} run {run}")
            output.append(float(np.percentile([float(row["total_ms"])
                                               for row in group], 95)))
        return output
    tested, reference = collect(name), collect(baseline)
    return {"round_p95_ms": tested, "p95_ms": float(np.median(tested)),
            "reference_round_p95_ms": reference,
            "reference_p95_ms": float(np.median(reference)),
            "no_round_regression": all(a <= b for a, b in zip(tested, reference)),
            "timing_source": str(path)}


def main() -> None:
    expected = json.loads((ART071 / "val200_indices.json").read_text(encoding="utf-8"))
    ids = [int(i) for i in expected["indices"]]
    if len(ids) != 200 or len(set(ids)) != 200:
        raise RuntimeError("VAL200 manifest invalid")
    variant_paths = {"R2": ("R_short", ART071 / "paired20_3runs.csv"),
                     "M2": ("M_short", ART071 / "paired20_3runs.csv")}
    for name in ("R4", "M4", "R6", "M6", "R8", "M8"):
        if (ART / "summaries" / f"{name}_val200.json").is_file():
            variant_paths[name] = (name, ART / "paired20_3runs.csv")
    rows = []
    for name, (timing_variant, path) in variant_paths.items():
        summary_path = ART / "summaries" / f"{name}_val200.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("dataset") != "val200" or summary.get("frames") != 200:
            raise RuntimeError(f"Invalid quality summary: {summary_path}")
        folder = ART / "rows" / name / "val200"
        per_frame = [json.loads((folder / f"{i:05d}.json").read_text(encoding="utf-8"))
                     for i in ids]
        if any(row["frame_index"] != i or row["frame_key"] != f"v067_validation:{i:05d}"
               for i, row in zip(ids, per_frame)):
            raise RuntimeError(f"Frame mismatch in {folder}")
        if sum(bool(row["top16"]) for row in per_frame) != summary["top16"]:
            raise RuntimeError(f"Quality count mismatch in {folder}")
        timing = timing_stats(path, timing_variant)
        source = folder
        row = {"name": name, "dataset": "val200", "frames": 200,
               "top16": int(summary["top16"]), "top1": int(summary["top1"]),
               "passed_quality": passes_threshold(int(summary["top16"]), 200),
               "quality_source": str(source), "quality_variant": name,
               "timing_variant": timing_variant, **timing,
               "pipeline": {"kind": "budget", "name": name}}
        rows.append(row)
    # R_full reference uses the same frozen timing frames and source as R2/M2.
    full_records = load_csv(ART071 / "paired20_3runs.csv")
    full_p95 = float(np.median([np.percentile(
        [float(r["total_ms"]) for r in full_records if r["variant"] == "R_full"
         and int(r["run"]) == run], 95) for run in (1, 2, 3)]))
    ranked = rank_validation200(rows, full_p95)
    save(ART / "budget_matrix.json", {"dataset": "val200", "frames": 200,
                                     "R_full_p95_ms": full_p95,
                                     "variants": sorted(rows, key=lambda row: row["name"])})
    candidates = [row for row in ranked if row["p95_ms"] <= 180.0]
    save(ART / "validation_candidates.json", {"dataset": "val200", "frames": 200,
                                             "candidates": candidates})
    decision = {"dataset": "val200", "frames": 200,
                "train_074": len(candidates) == 0,
                "reason": ("At least one budget passes 151/200 and p95 <= 180 ms; "
                           "conditional training is skipped" if candidates else
                           "No budget satisfies both the quality and speed targets"),
                "best_candidate": candidates[0]["name"] if candidates else None,
                "passing_variants": [row["name"] for row in ranked],
                "skipped_untested": [n for n in ("R6", "R8", "M8")
                                     if n not in variant_paths],
                "072_decision_source": str(WORK / "artifacts/072/decision_073_074.json")}
    save(ART / "decision_074.json", decision)
    save(ART / "pool_policy.json", {
        "dataset": "val200", "frames": 200, "use_unified_pool": False,
        "use_2x4_rematch": False,
        "reason": "072 found no intermediate top-16 loss and only four changed-correspondence frames",
        "evidence": str(WORK / "artifacts/072/decision_073_074.json")})
    with (ART / "validation200.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("dataset", "variant", "frame_index",
                                                   "frame_key", "top1", "top16"))
        writer.writeheader()
        for entry in sorted(rows, key=lambda item: item["name"]):
            for i in ids:
                old = json.loads((ART / "rows" / entry["name"] / "val200" /
                                  f"{i:05d}.json").read_text(encoding="utf-8"))
                writer.writerow({"dataset": "val200", "variant": entry["name"],
                                 "frame_index": i, "frame_key": old["frame_key"],
                                 "top1": old["top1"], "top16": old["top16"]})
    save(ART / "config.json", {
        "dataset": "val200", "frames": 200, "timing_frames": 20,
        "budgets_completed": [row["name"] for row in rows],
        "budgets_skipped": decision["skipped_untested"],
        "coarse_enabled": False, "outer": 1,
        "library_starts": 16, "threshold_successes": 151,
        "reference_timing_reused_from_071": True})
    (ART / "commands.txt").write_text(
        "python -m pose_v07.phase073_run reuse --variant R2\n"
        "python -m pose_v07.phase073_run reuse --variant M2\n"
        "python -m pose_v07.phase073_run quality --dataset val200 --variant M4\n"
        "python -m pose_v07.phase073_run quality --dataset val200 --variant R4\n"
        "python -m pose_v07.phase073_run quality --dataset val200 --variant M6\n"
        "python -m pose_v07.phase073_run summarize --dataset val200 --variant M4\n"
        "python -m pose_v07.phase073_run summarize --dataset val200 --variant R4\n"
        "python -m pose_v07.phase073_run summarize --dataset val200 --variant M6\n"
        "python -m pose_v07.phase073_run timing --variants R4 M4 M6\n"
        "python -m pose_v07.phase073_finalize\n", encoding="utf-8")
    _write_figure(rows, full_p95)
    table = "\n".join(
        f"| {row['name']} | {row['top16']}/200 | {row['p95_ms']:.2f} ms | "
        f"{'是' if row['passed_quality'] else '否'} |"
        for row in sorted(rows, key=lambda item: item["name"]))
    report = (
        "# v0.7.3 有限精调预算结果\n\n"
        "固定200帧中，至少151帧正确即超过75%。正式时间是固定20帧、三轮的整帧p95中位数；"
        "R2/M2及完整参考方案沿用071的计时记录，其他三种配置在本阶段测得。\n\n"
        "| 配置 | Top-16通过 | 整帧p95 | 过线 |\n|---|---:|---:|---|\n"
        f"{table}\n\n"
        "M4达到156/200、约117毫秒；M2达到154/200、约119毫秒。两者速度差很小，"
        "且计时发生在不同的空闲时段，因此暂不能断言M4稳定快于M2。M6多通过一帧，"
        "但约122毫秒。R4约108毫秒，却只通过148帧。\n\n"
        "072没有找到中间截取丢失正确候选，只有4帧符合重新匹配触发证据；"
        "因此本阶段未运行这两类额外实验。R6/R8/M8也未启动：增步配置已表现出"
        "随步数增加的耗时，没有显示接近100毫秒的希望；已有合格方案。\n\n"
        "质量结果来自同一开发验证集，不能据此证明新数据也超过75%。"
        "最终选型交给075读取现有结果决定。\n")
    (ART / "REPORT.md").write_text(report, encoding="utf-8")
    save(ART / "STATUS.json", {
        "phase": "073", "status": "complete", "dataset": "val200",
        "frames": 200, "updated_utc": datetime.now(timezone.utc).isoformat(),
        "next_step": "phase075; phase074 is skipped by decision_074.json"})
    print(json.dumps(decision, ensure_ascii=False), flush=True)


def _write_figure(rows: list[dict], full_p95: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for row in rows:
        color = "#b24b32" if row["name"].startswith("M") else "#275d9c"
        ax.scatter(row["top16"] / 200 * 100, row["p95_ms"], s=70,
                   color=color, zorder=3)
        ax.annotate(row["name"], (row["top16"] / 200 * 100,
                                     row["p95_ms"]), xytext=(5, 4),
                    textcoords="offset points", fontsize=10)
    ax.axvline(75, color="0.4", ls="--", lw=1)
    ax.axhline(100, color="0.4", ls=":", lw=1)
    ax.axhline(180, color="0.75", ls=":", lw=1)
    ax.set(xlabel="Top-16 correct frames (%)", ylabel="Whole-pipeline p95 (ms)",
           title="v0.7.3: fixed 200 frames; timing on fixed 20")
    ax.grid(alpha=.2)
    fig.savefig(ART / "quality_speed.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
