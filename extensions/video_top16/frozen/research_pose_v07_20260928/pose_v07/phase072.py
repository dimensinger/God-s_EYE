"""v0.7.2 offline diagnosis of model suggestions, refinement and ranking."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .common import WORK, dataset_rows, infer_from_starts, make_pipeline, read_jsonl
from .phase072_trace import (isolated_parent_work, judge_trace, replay_controls,
                             state_from_candidate, trace_model_suggestions)

ART = WORK / "artifacts/072"
SOURCE = WORK / "artifacts/071"
def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                  allow_nan=False), encoding="utf-8")
    pending.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)


def inputs(dataset: str) -> tuple[list[dict], list[dict], list[int], dict, dict]:
    if dataset != "val200":
        raise ValueError("v0.7.2 diagnoses only the frozen VAL200 frames")
    observations, gt, ids = dataset_rows(dataset)
    path = SOURCE / "starts" / f"{dataset}.jsonl"
    if not path.is_file():
        path = SOURCE / "starts/val256.jsonl"
    starts = {int(row["frame_index"]): row for row in read_jsonl(path)}
    if not set(ids) <= set(starts):
        raise RuntimeError(f"Incomplete starts: {path}")
    result = {}
    for variant in ("R_full", "R_short", "M_short"):
        path = SOURCE / "quality" / dataset / f"{variant}.jsonl"
        if not path.is_file():
            path = SOURCE / "quality/val256" / f"{variant}.jsonl"
        result[variant] = {int(row["frame_index"]): row for row in read_jsonl(path)}
        if not set(ids) <= set(result[variant]):
            raise RuntimeError(f"Incomplete {variant}: {path}")
    for i in ids:
        key = observations[i]["frame_key"]
        if (gt[i]["frame_key"] != key or starts[i]["frame_key"] != key or
                any(result[v][i]["frame_key"] != key for v in result)):
            raise RuntimeError(f"Frame key mismatch at {dataset}/{i}")
    return observations, gt, ids, starts, result


def _success(row: dict) -> bool:
    return bool(row["judgment"]["top16"])


def selected_detail_ids(ids: list[int], results: dict) -> list[int]:
    """Pick up to ten differing frames, exactly as the amended plan states."""
    ordered = sorted(ids, key=lambda i: results["R_full"][i]["frame_key"])
    full_loss = [i for i in ordered if _success(results["R_full"][i])
                 and not _success(results["M_short"][i])][:5]
    short_loss = [i for i in ordered if _success(results["R_short"][i])
                  and not _success(results["M_short"][i])][:3]
    model_gain = [i for i in ordered if _success(results["M_short"][i])
                  and not _success(results["R_short"][i])][:2]
    return list(dict.fromkeys(full_loss + short_loss + model_gain))


def _same_candidates(a: list[dict], b: list[dict]) -> bool:
    return (len(a) == len(b) and all(np.array_equal(
        state_from_candidate(x), state_from_candidate(y))
        for x, y in zip(a, b)))


def _count_conservation(individual: dict, work_counts: dict) -> dict[str, bool]:
    conserved = ("matrix_steps", "accepted_steps", "rejected_steps",
                 "invalid_trials", "matching_evaluations",
                 "geometry_evaluations", "probe_calls", "boundary_fallbacks")
    return {
        name: all(sum(int(item.get("coarse_counts", {}).get(key, 0)) +
                      int(item.get("strict_counts", {}).get(key, 0))
                      for item in individual[name]) ==
                  sum(int(work_counts[name].get(stage, {}).get(key, 0))
                      for stage in ("coarse", "strict"))
                  for key in conserved)
        for name in individual}


def _attach_template_ids(trace: dict, selection: dict) -> None:
    ids = selection.get("template_ids", [])
    if ids and len(ids) < len(trace.get("starts", [])):
        raise RuntimeError("Selection has fewer template IDs than starts")
    for row in trace.get("starts", []):
        row["template_id"] = ids[row["parent_index"]] if ids else None


def _causes(row: dict) -> list[str]:
    stages = row["stages"]
    judgments = row["candidate_judgments"]
    final_hit = row["final_M_short_hit"]
    causes = []
    if (not final_hit and stages["M_short"]["pre_first_hit"] and
            not stages["M_short"]["first_top16_hit"]):
        causes.append("first_sort_lost")
    if (not final_hit and stages["M_short"]["first_top16_hit"]):
        causes.append("final_sort_lost")
    by_stage = lambda name: [r for r in judgments if r["stage"] == name and r["pass_all"]]
    short_by_parent = {r["parent_index"] for r in by_stage("R_short:pre_first_top16")}
    model_by_parent = {r["parent_index"] for r in by_stage("M_short:pre_first_top16")}
    full_by_parent = {r["parent_index"] for r in by_stage("M_full:pre_first_top16")}
    accepted = {r["parent_index"] for r in row["model_trace"]["starts"] if r["accepted"]}
    if any(p in full_by_parent and p not in model_by_parent
           for p in full_by_parent):
        causes.append("insufficient_short_refinement")
    if any(p in accepted and p in short_by_parent and p not in model_by_parent
           for p in short_by_parent):
        causes.append("model_suggestion_regressed")
    if any(r["pass_all"] and r["source"] in ("nonimproving", "invalid")
           for r in by_stage("model_raw_proposal")):
        causes.append("useful_suggestion_rejected")
    if any(item["teacher_gt_pass"] and item["teacher_improved"] and
           item["teacher_raw_cosine"] is not None
           and item["teacher_raw_cosine"] < 0 for item in row["teacher_alignment"]):
        causes.append("model_direction_conflict")
    if row["score_geometry_conflict_parents"]:
        causes.append("score_geometry_conflict")
    if not final_hit and not any(stages[name]["pre_first_hit"] for name in stages):
        causes.append("no_recovery_in_existing_16")
    if not causes and not final_hit:
        causes.append("unexplained")
    return causes


def _alignment(proposal: dict, controls: dict, judgments: list[dict]) -> list[dict]:
    from pose_v06.teacher_067 import target

    result = []
    teachers = controls["R_full"]["teacher_states"]
    correct_teacher_parents = {item["parent_index"] for item in judgments
                               if item["stage"] == "R_full:pre_first_top16" and
                               item["source"] == "refined" and item["pass_all"]}
    for row in proposal["starts"]:
        parent = row["parent_index"]
        report = teachers[parent]["report"]
        improved = bool(report.get("support", 0) > 0 and
                        report.get("score", float("inf")) <
                        report.get("initial", float("inf")) - 1e-10)
        raw = row["passes"][0].get("raw_network_delta") if row["passes"] else None
        cosine = None
        clipped = None
        if improved and raw is not None:
            teacher, clipped = target(np.asarray(teachers[parent]["start"], float),
                                      np.asarray(teachers[parent]["refined"], float))
            raw = np.asarray(raw, float)
            denominator = float(np.linalg.norm(raw) * np.linalg.norm(teacher))
            if denominator > 1e-10:
                cosine = float(np.dot(raw, teacher) / denominator)
        result.append(dict(parent_index=parent,
                           teacher_gt_pass=parent in correct_teacher_parents,
                           teacher_improved=improved,
                           teacher_target_clipped=clipped,
                           teacher_raw_cosine=cosine))
    return result


def _score_geometry_conflicts(proposal: dict, judgments: list[dict]) -> list[int]:
    stages = {}
    for item in judgments:
        if item["stage"] in ("original_start", "model_raw_proposal"):
            stages[(item["parent_index"], item["stage"])] = item
    result = []
    for entry in proposal["starts"]:
        parent = entry["parent_index"]
        if not entry["accepted"]:
            continue
        a = stages.get((parent, "original_start"))
        b = stages.get((parent, "model_raw_proposal"))
        if (a is None or b is None or a.get("min_coverage") is None or
                b.get("min_coverage") is None):
            continue
        step = next((part for part in entry["passes"] if part.get("accepted")), None)
        if (step is not None and step.get("proposal", {}).get("cost") is not None and
                step["proposal"]["cost"] < step["before"]["cost"] and
                b["min_coverage"] < a["min_coverage"] - .1):
            result.append(parent)
    return result


def trace_one(i: int, observations: list[dict], gt: list[dict],
              starts: dict, results: dict, pipes: dict) -> dict:
    obs = observations[i]
    states = starts[i]["starts"]
    proposal = trace_model_suggestions(pipes["M_short"], obs, states)
    _attach_template_ids(proposal, starts[i].get("selection", {}))
    controls = replay_controls(pipes["R_full"], pipes["R_short"],
                               pipes["M_short"], obs, states, proposal)
    for name in ("R_full", "R_short", "M_short"):
        # The short routes perform a second merge after the internal first
        # Top-16.  Compare that complete replay with the frozen 071 result.
        if name == "R_full":
            replayed = controls[name]
        else:
            replayed, _, _ = infer_from_starts(pipes[name], obs, states)
        if not _same_candidates(replayed["candidates"],
                                results[name][i]["prediction"]["candidates"]):
            raise RuntimeError(f"{name} same-start replay changed candidates at {i}")
    stages, judged = judge_trace(gt[i], obs, states, proposal, controls,
                                 pipes["R_full"], pipes["R_short"],
                                 pipes["M_short"])
    # Only the model route is needed to decide whether a second matching
    # round deserves a trial.  Replaying all four routes per parent added
    # substantial diagnostic time without changing that decision.
    individual = {"M_short": isolated_parent_work(
        obs, pipes["M_short"], pipes["M_short"].short_cfg,
        controls["M_short"]["teacher_states"])}
    row = dict(frame_index=i, frame_key=obs["frame_key"],
               model_trace=proposal, stages=stages,
               candidate_judgments=judged,
               final_R_full_hit=_success(results["R_full"][i]),
               final_R_short_hit=_success(results["R_short"][i]),
               final_M_short_hit=_success(results["M_short"][i]),
               work_counts={name: controls[name].get("stage_counts", {})
                            for name in controls},
               isolated_parent_work=individual,
               teacher_states={name: controls[name].get("teacher_states", [])
                               for name in controls})
    row["individual_counts_match_batch"] = _count_conservation(
        individual, row["work_counts"])
    row["teacher_alignment"] = _alignment(proposal, controls, judged)
    row["score_geometry_conflict_parents"] = _score_geometry_conflicts(proposal, judged)
    row["causes"] = _causes(row)
    return row


def run(dataset: str, detailed: bool, frame_subset: list[int] | None = None) -> None:
    previous = SOURCE / "STATUS.json"
    if (not previous.is_file() or
            json.loads(previous.read_text(encoding="utf-8")).get("status") != "complete"):
        raise RuntimeError("Phase 071 must complete before Phase 072 analysis")
    observations, gt, ids, starts, results = inputs(dataset)
    model = make_pipeline("M_short")
    pipes = {"M_short": model}
    if detailed:
        if dataset != "dev100":
            raise ValueError("Detailed candidate judging is fixed to dev100")
        pipes.update(R_full=make_pipeline("R_full"),
                     R_short=make_pipeline("R_short"))
        selected = selected_detail_ids(ids, results)
    else:
        selected = ids
    if frame_subset is not None:
        unknown = set(frame_subset) - set(selected)
        if unknown:
            raise ValueError(f"Frames outside selected {dataset} set: {sorted(unknown)}")
        selected = [i for i in selected if i in set(frame_subset)]
    folder = ART / ("detail" if detailed else "light") / dataset
    folder.mkdir(parents=True, exist_ok=True)
    progress = ART / f"progress_{'detail' if detailed else 'light'}_{dataset}_{os.getpid()}.json"
    for n, i in enumerate(selected, 1):
        path = folder / f"{i:05d}.json"
        if path.is_file():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous["frame_key"] != observations[i]["frame_key"]:
                raise RuntimeError(f"Stale trace: {path}")
            continue
        if detailed:
            row = trace_one(i, observations, gt, starts, results, pipes)
        else:
            proposal = trace_model_suggestions(model, observations[i],
                                               starts[i]["starts"])
            _attach_template_ids(proposal, starts[i].get("selection", {}))
            row = dict(frame_index=i, frame_key=observations[i]["frame_key"],
                       model_trace=proposal,
                       top16={v: _success(results[v][i]) for v in results},
                       candidate_count={v: len(results[v][i]["prediction"]["candidates"])
                                        for v in results})
        write_json(path, row)
        if n % 25 == 0:
            write_json(progress, dict(pid=os.getpid(), dataset=dataset,
                                      mode="detail" if detailed else "light",
                                      completed_frames=n, total_frames=len(selected),
                                      updated_utc=datetime.now(timezone.utc).isoformat()))
            print(f"072 {dataset} {'detail' if detailed else 'light'} {n}/{len(selected)}",
                  flush=True)
    write_json(progress, dict(pid=os.getpid(), dataset=dataset,
                              mode="detail" if detailed else "light",
                              completed_frames=len(selected), total_frames=len(selected),
                              updated_utc=datetime.now(timezone.utc).isoformat()))


def check_one(i: int = 39) -> dict:
    """One-frame interface check while 071 is still computing its full tables."""
    from time import perf_counter
    from tools.pose_speedup_v041.full500 import judge_until_hit

    observations, gt, ids = dataset_rows("dev100")
    if i not in ids:
        raise ValueError(f"Frame {i} is outside fixed dev100")
    cached = {int(row["frame_index"]): row for row in
              read_jsonl(SOURCE / "starts/dev100.jsonl")}
    states = cached[i]["starts"]
    pipes = {name: make_pipeline(name) for name in ("R_full", "R_short", "M_short")}
    results = {}
    for name in ("R_full", "R_short", "M_short"):
        prediction, selection, _ = infer_from_starts(
            pipes[name], observations[i], states, cached[i].get("selection"))
        results[name] = {i: dict(frame_index=i,
                                 frame_key=observations[i]["frame_key"],
                                 prediction=prediction, selection=selection,
                                 judgment=judge_until_hit(prediction, gt[i]))}
    started = perf_counter()
    row = trace_one(i, observations, gt, {i: cached[i]}, results, pipes)
    row["diagnostic_elapsed_ms"] = (perf_counter() - started) * 1000
    write_json(ART / "precheck" / f"{i:05d}.json", row)
    result = dict(frame_key=row["frame_key"],
                  first_pool=row["stages"]["M_short"]["pre_first_pool"],
                  first_top16=row["stages"]["M_short"]["first_top16_count"],
                  causes=row["causes"],
                  diagnostic_elapsed_ms=row["diagnostic_elapsed_ms"])
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def summarize() -> None:
    light = {}
    for dataset in ("dev100", "val256"):
        _, _, ids, _, _ = inputs(dataset)
        folder = ART / "light" / dataset
        rows = [json.loads((folder / f"{i:05d}.json").read_text(encoding="utf-8"))
                for i in ids]
        light[dataset] = rows
    _, _, ids, _, results = inputs("dev100")
    detailed_ids = selected_detail_ids(ids, results)
    details = [json.loads((ART / "detail/dev100" / f"{i:05d}.json").read_text(
        encoding="utf-8")) for i in detailed_ids]
    for row in details:
        if "individual_counts_match_batch" not in row:
            row["individual_counts_match_batch"] = _count_conservation(
                row["isolated_parent_work"], row["work_counts"])
            write_json(ART / "detail/dev100" / f"{row['frame_index']:05d}.json", row)
    write_jsonl(ART / "traces.jsonl", light["dev100"] + light["val256"])
    judgments = [dict(frame_key=row["frame_key"], frame_index=row["frame_index"],
                      **item)
                 for row in details for item in row["candidate_judgments"]]
    write_jsonl(ART / "candidate_judgments.jsonl", judgments)
    cause_rows = [dict(frame_index=row["frame_index"], frame_key=row["frame_key"],
                       old_hit=row["final_R_full_hit"], model_hit=row["final_M_short_hit"],
                       causes=";".join(row["causes"])) for row in details]
    with (ART / "failure_causes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(cause_rows[0]))
        writer.writeheader()
        writer.writerows(cause_rows)
    evidence = {}
    for dataset, rows in light.items():
        accepted = sum(sum(int(item["accepted"]) for item in row["model_trace"]["starts"])
                       for row in rows)
        suggested = sum(sum(len(item["passes"]) for item in row["model_trace"]["starts"])
                        for row in rows)
        quality = {v: sum(row["top16"][v] for row in rows)
                   for v in ("R_full", "R_short", "M_short")}
        evidence[dataset] = dict(frames=len(rows), suggestions=suggested,
                                 accepted=accepted, quality=quality,
                                 gained=sum(row["top16"]["M_short"] and
                                            not row["top16"]["R_full"] for row in rows),
                                 lost=sum(row["top16"]["R_full"] and
                                          not row["top16"]["M_short"] for row in rows))
    evidence["detailed_frames"] = len(details)
    evidence["first_sort_lost_frames"] = [r["frame_key"] for r in details
                                          if "first_sort_lost" in r["causes"]]
    evidence["final_sort_lost_frames"] = [r["frame_key"] for r in details
                                          if "final_sort_lost" in r["causes"]]
    evidence["short_budget_limited_frames"] = [r["frame_key"] for r in details
                                                if "insufficient_short_refinement" in r["causes"]]
    evidence["isolated_replay_mismatch"] = [dict(
        frame_key=r["frame_key"], route=name,
        parents=[item["parent_index"] for item in items
                 if item.get("valid_parent") and
                 not item["isolated_replay_matches_batch"]])
        for r in details for name, items in r["isolated_parent_work"].items()
        if any(item.get("valid_parent") and
               not item["isolated_replay_matches_batch"] for item in items)]
    evidence["individual_count_mismatch"] = [dict(
        frame_key=r["frame_key"], routes=[name for name, ok in
                                           r["individual_counts_match_batch"].items()
                                           if not ok])
        for r in details if not all(r["individual_counts_match_batch"].values())]
    evidence["short_changed_correspondence_frames"] = [
        r["frame_key"] for r in details if any(
            item.get("changed_slot_count", 0) > 0
            for item in r["isolated_parent_work"]["M_short"])]
    write_json(ART / "budget_evidence.json", evidence)
    counts = Counter(cause for row in details for cause in row["causes"])
    model_problem_causes = ("model_suggestion_regressed",
                            "useful_suggestion_rejected",
                            "model_direction_conflict",
                            "score_geometry_conflict")
    model_problem = [r for r in details if r["final_R_full_hit"] and
                     not r["final_M_short_hit"] and
                     any(cause in r["causes"] for cause in model_problem_causes)]
    write_json(ART / "decision_073_074.json", dict(
        evidence_source="artifacts/072/detail/dev100/*.json",
        cause_counts=dict(counts),
        budget_frames=evidence["short_budget_limited_frames"],
        first_sort_lost_frames=evidence["first_sort_lost_frames"],
        final_sort_lost_frames=evidence["final_sort_lost_frames"],
        model_direction_or_acceptance_frames=[r["frame_key"] for r in model_problem],
        model_direction_or_acceptance_records=[dict(
            frame_key=r["frame_key"], causes=[cause for cause in r["causes"]
                                               if cause in model_problem_causes],
            raw_trace=str(ART / "detail/dev100" / f"{r['frame_index']:05d}.json"))
            for r in model_problem],
        train074_evidence_at_least_five=len(model_problem) >= 5,
        val256_changed_correspondence_failures=None,
        val256_correspondence_note=(
            "072轻量统计未逐候选重放VAL256；073若测试两轮匹配，"
            "须先在VAL256失败帧另行量出至少5帧证据。"),
        note="模型训练还需073完整结果与标签/输入审计；这里仅是072候选证据。"))
    comparison = dict(light={k: v for k, v in evidence.items()
                             if k in ("dev100", "val256")},
                      causes=dict(counts))
    write_json(ART / "comparison.json", comparison)
    write_json(ART / "config.json", dict(
        source_phase="071", fixed_dev100=list(ids),
        historical_gains=list(HISTORICAL_GAIN),
        historical_losses=list(HISTORICAL_LOSS),
        detailed_frame_indices=detailed_ids,
        judge="tools.pose_mixed_joint.judge_cache.MemoJudge",
        first_pool="solve_starts_batch(return_teacher_states=True)",
        online_changes=False))
    from .phase072_plot import plots
    figures = plots()
    write_json(ART / "STATUS.json", dict(
        phase="072", status="complete", completed_frames=dict(
            dev100_light=100, val256_light=256, detailed=len(details)),
        updated_utc=datetime.now(timezone.utc).isoformat(),
        next_step="073", online_changes=False))
    (ART / "commands.txt").write_text(
        "python -m pose_v07.run phase072 light --dataset dev100\n"
        "python -m pose_v07.run phase072 light --dataset val256\n"
        "python -m pose_v07.run phase072 detail --dataset dev100\n"
        "python -m pose_v07.run phase072 summarize\n", encoding="utf-8")
    report = [
        "# v0.7.2 逐候选诊断",
        "",
        "本阶段只分析已有16个起点的处理过程。下列统计来自固定100帧和验证256帧；逐候选真值检查仅离线使用。",
        "",
        f"- 固定100帧：完整调整 {evidence['dev100']['quality']['R_full']}/100；"
        f"短调整 {evidence['dev100']['quality']['R_short']}/100；"
        f"模型加短调整 {evidence['dev100']['quality']['M_short']}/100。",
        f"- 验证256帧：完整调整 {evidence['val256']['quality']['R_full']}/256；"
        f"短调整 {evidence['val256']['quality']['R_short']}/256；"
        f"模型加短调整 {evidence['val256']['quality']['M_short']}/256。",
        f"- 深入检查 {len(details)} 帧，其中第一次截取丢失正确候选 "
        f"{len(evidence['first_sort_lost_frames'])} 帧，第二次截取丢失 "
        f"{len(evidence['final_sort_lost_frames'])} 帧，证据指向短调整次数不足 "
        f"{len(evidence['short_budget_limited_frames'])} 帧。",
        "",
        "原因标签可重叠，且只说明现有16个起点的这几种处理结果。"
        "下一步按完整数据的75%正确率底线和速度选择方案。",
        "",
        f"图表与逐帧记录：`{ART / 'figures'}`、`{ART / 'detail/dev100'}`。",
        "",
    ]
    (ART / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(dict(**comparison, figure_count=len(figures["outputs"])),
                     ensure_ascii=False), flush=True)


def main(argv: list[str] | None = None) -> None:
    # The amended plan uses one frozen VAL200 set and no historical whole-set
    # diagnostic passes.  Keep the old functions above for archived traces,
    # but send every live entry point to the bounded implementation.
    from .phase072_v200 import main as val200_main
    val200_main(argv)
    return
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv in (["phase072"], ["run_all"]):
        previous = SOURCE / "STATUS.json"
        if (not previous.is_file() or
                json.loads(previous.read_text(encoding="utf-8")).get("status") != "complete"):
            raise RuntimeError("Phase 071 must complete before full Phase 072")
        write_json(ART / "STATUS.json", dict(phase="072", status="running",
                   pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(),
                   next_step="light_dev100"))
        run("dev100", False)
        run("val256", False)
        run("dev100", True)
        summarize()
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("light", "detail", "summarize", "check_one"))
    parser.add_argument("--dataset", choices=("dev100", "val256"))
    parser.add_argument("--frame", type=int, default=39)
    parser.add_argument("--frames", type=int, nargs="+")
    args = parser.parse_args(argv)
    if args.mode == "summarize":
        summarize()
    elif args.mode == "check_one":
        check_one(args.frame)
    else:
        if args.dataset is None:
            parser.error("light/detail require --dataset")
        run(args.dataset, args.mode == "detail", args.frames)


if __name__ == "__main__":
    main()
