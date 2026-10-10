"""Bounded VAL200 diagnosis for v0.7.2.  No whole-set pose inference."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from .common import WORK, make_pipeline
from .phase072 import (ART, SOURCE, _success, inputs, selected_detail_ids,
                       trace_one, write_json, write_jsonl)


def _selected() -> tuple[list[dict], list[dict], dict, dict, list[int]]:
    observations, truth, ids, starts, results = inputs("val200")
    selected = selected_detail_ids(ids, results)
    if len(selected) > 10 or not set(selected) <= set(ids):
        raise RuntimeError("Selected diagnostic frames exceed the frozen VAL200 set")
    return observations, truth, starts, results, selected


def run_detail(frame_subset: list[int] | None = None) -> None:
    status_path = SOURCE / "STATUS.json"
    if (not status_path.is_file() or
            json.loads(status_path.read_text(encoding="utf-8")).get("status") != "complete"):
        raise RuntimeError("Phase 071 must complete before v0.7.2 diagnosis")
    observations, truth, starts, results, selected = _selected()
    if frame_subset is not None:
        unknown = set(frame_subset) - set(selected)
        if unknown:
            raise ValueError(f"Frames outside the selected VAL200 set: {sorted(unknown)}")
        selected = [i for i in selected if i in set(frame_subset)]
    folder = ART / "detail/val200"
    folder.mkdir(parents=True, exist_ok=True)
    pipes = {name: make_pipeline(name) for name in ("R_full", "R_short", "M_short")}
    write_json(ART / "STATUS.json", dict(phase="072", status="running",
        pid=os.getpid(), selected_frame_indices=selected,
        completed_frames=sum((folder / f"{i:05d}.json").is_file() for i in selected),
        updated_utc=datetime.now(timezone.utc).isoformat()))
    for number, i in enumerate(selected, 1):
        path = folder / f"{i:05d}.json"
        if path.is_file():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("frame_key") != observations[i]["frame_key"]:
                raise RuntimeError(f"Stale diagnostic record: {path}")
            continue
        row = trace_one(i, observations, truth, starts, results, pipes)
        write_json(path, row)
        write_json(ART / "STATUS.json", dict(phase="072", status="running",
            pid=os.getpid(), selected_frame_indices=selected,
            completed_frames=number,
            updated_utc=datetime.now(timezone.utc).isoformat()))
        print(f"072 diagnostic {number}/{len(selected)} frame {i}", flush=True)


def summarize() -> None:
    observations, _, _, results, selected = _selected()
    folder = ART / "detail/val200"
    details = []
    for i in selected:
        path = folder / f"{i:05d}.json"
        if not path.is_file():
            raise RuntimeError(f"Missing selected diagnostic frame: {path}")
        item = json.loads(path.read_text(encoding="utf-8"))
        if item["frame_key"] != observations[i]["frame_key"]:
            raise RuntimeError(f"Frame key mismatch: {path}")
        details.append(item)
    write_jsonl(ART / "traces.jsonl", details)
    judged = [dict(frame_key=row["frame_key"], frame_index=row["frame_index"], **item)
              for row in details for item in row["candidate_judgments"]]
    write_jsonl(ART / "candidate_judgments.jsonl", judged)
    causes = Counter(cause for row in details for cause in row["causes"])
    with (ART / "failure_causes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream,
            fieldnames=("frame_index", "frame_key", "R_full_hit", "R_short_hit", "M_short_hit", "causes"))
        writer.writeheader()
        for row in details:
            writer.writerow(dict(frame_index=row["frame_index"], frame_key=row["frame_key"],
                R_full_hit=int(row["final_R_full_hit"]),
                R_short_hit=int(row["final_R_short_hit"]),
                M_short_hit=int(row["final_M_short_hit"]),
                causes=";".join(row["causes"])))
    quality = {name: sum(_success(results[name][i]) for i in
                         [int(x) for x in json.loads((SOURCE / "val200_indices.json").read_text(encoding="utf-8"))["indices"]])
               for name in ("R_full", "R_short", "M_short")}
    lost_first = [r["frame_key"] for r in details if "first_sort_lost" in r["causes"]]
    lost_final = [r["frame_key"] for r in details if "final_sort_lost" in r["causes"]]
    budget = [r["frame_key"] for r in details if "insufficient_short_refinement" in r["causes"]]
    changed = [r["frame_key"] for r in details if not r["final_M_short_hit"] and
               any(s["accepted"] for s in r["model_trace"]["starts"]) and
               any(item.get("changed_slot_count", 0) > 0 for item in
                   r["isolated_parent_work"]["M_short"])]
    model_causes = {"model_suggestion_regressed", "useful_suggestion_rejected",
                    "model_direction_conflict", "score_geometry_conflict"}
    model_problem = [r["frame_key"] for r in details if
                     r["final_R_full_hit"] and not r["final_M_short_hit"] and
                     model_causes.intersection(r["causes"])]
    decision = dict(evidence_source="artifacts/072/detail/val200/*.json",
        selected_frame_keys=[r["frame_key"] for r in details],
        cause_counts=dict(causes), budget_frames=budget,
        first_sort_lost_frames=lost_first, final_sort_lost_frames=lost_final,
        intermediate_top16_lost_true_candidate=bool(lost_first or lost_final),
        intermediate_top16_lost_frame_keys=list(dict.fromkeys(lost_first + lost_final)),
        changed_correspondences_after_accepted_step=len(changed) >= 5,
        changed_correspondences_frame_keys=changed,
        changed_correspondences_count=len(changed),
        model_direction_or_acceptance_frames=model_problem,
        train074_evidence_at_least_five=len(model_problem) >= 5,
        note="Evidence is from at most ten selected VAL200 frames; it is not a population rate.")
    write_json(ART / "decision_073_074.json", decision)
    write_json(ART / "budget_evidence.json", dict(
        diagnostic_frames=len(details), quality_val200=quality,
        first_sort_lost_frames=lost_first, final_sort_lost_frames=lost_final,
        short_budget_limited_frames=budget,
        changed_correspondences_after_accepted_step=changed,
        total_geometry_evaluations=sum(
            int(stage.get("geometry_evaluations", 0))
            for r in details for counts in r["work_counts"].values()
            for stage in counts.values() if isinstance(stage, dict))))
    write_json(ART / "comparison.json", dict(quality_val200=quality,
        selected_diagnostic_frames=len(details), causes=dict(causes)))
    write_json(ART / "config.json", dict(source_phase="071",
        source_indices=str(SOURCE / "val200_indices.json"),
        selected_frame_indices=selected, judge="existing continuous projection judge",
        online_changes=False))
    from .phase072_plot import plots
    figures = plots()
    report = ["# v0.7.2 少量差异帧诊断", "",
        f"固定200帧已有结果：完整调整 {quality['R_full']}/200，短调整 {quality['R_short']}/200，模型加短调整 {quality['M_short']}/200。",
        f"从其中选出{len(details)}帧差异进行深入检查；原因可以同时出现在一帧上，不能把这些比例推广到全部200帧。",
        f"第一次排序丢失正确候选：{len(lost_first)}帧；后一次排序丢失：{len(lost_final)}帧；短调整可能不足：{len(budget)}帧。",
        f"模型接受修正后点对应发生改变、且模型路线最终失败：{len(changed)}帧。",
        f"下一阶段所需的逐帧证据见 `{ART / 'decision_073_074.json'}`，图见 `{ART / 'figures'}`。", ""]
    (ART / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    (ART / "commands.txt").write_text(
        "python -m pose_v07.run phase072 detail --dataset val200\n"
        "python -m pose_v07.run phase072 summarize\n", encoding="utf-8")
    write_json(ART / "STATUS.json", dict(phase="072", status="complete",
        completed_frames=len(details), selected_frame_indices=selected,
        quality_val200=quality, figure_count=len(figures["outputs"]),
        next_step="073", updated_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(quality_val200=quality, selected=len(details),
                          causes=dict(causes)), ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> None:
    argv = list(argv or [])
    if not argv or argv in (["phase072"], ["run_all"]):
        run_detail()
        summarize()
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("detail", "summarize"))
    parser.add_argument("--dataset", choices=("val200",))
    parser.add_argument("--frames", type=int, nargs="+")
    args = parser.parse_args(argv)
    if args.mode == "detail":
        run_detail(args.frames)
    else:
        summarize()
