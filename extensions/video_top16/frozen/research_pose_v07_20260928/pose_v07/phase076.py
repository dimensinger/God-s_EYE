"""v0.7.6: source-backed reports from existing VAL200 and paired20 records.

No inference, GT read, new dataset generation, or quality scoring occurs here.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

from .common import WORK
from .phase075 import _frame_lists, _rows, _source_path, _flag, read_json, write_json

ART = WORK / "artifacts/076"
P75 = WORK / "artifacts/075"
CONFIG = WORK / "configs/selected_config.json"


def status(state, **extra):
    write_json(ART / "STATUS.json", dict(phase="076", status=state,
        pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(), **extra))


def inputs():
    state = read_json(P75 / "STATUS.json")
    if state.get("status") not in ("complete", "skipped"):
        raise RuntimeError("Phase 075 has not finished")
    selected = read_json(CONFIG)
    comparison = read_json(P75 / "comparison.json")
    decision = read_json(P75 / "selection.json")
    accepted = read_json(P75 / "acceptance_development.json")
    if selected.get("dataset") != "val200" or selected.get("frames") != 200:
        raise RuntimeError("Only frozen VAL200 results are allowed")
    if accepted.get("selected") != selected.get("name") or accepted.get("frames") != 200:
        raise RuntimeError("Frozen selection and acceptance disagree")
    if decision.get("selected") != selected.get("name"):
        raise RuntimeError("Decision and frozen selection disagree")
    return selected, comparison, decision, accepted


def quality_flags(source, variant):
    indices, keys, _ = _frame_lists()
    found = {}
    for row in _rows(_source_path(source)):
        if row.get("variant", variant) != variant or row.get("dataset", "val200") != "val200":
            continue
        index = int(row["frame_index"])
        if index not in keys or row.get("frame_key") != keys[index] or index in found:
            raise RuntimeError(f"Invalid existing VAL200 row: {source}, {index}")
        value = row.get("top16")
        if value is None:
            value = row.get("judgment", {}).get("top16")
        found[index] = _flag(value)
    if set(found) != set(indices):
        raise RuntimeError(f"Incomplete existing VAL200 rows: {source}: {len(found)}/200")
    return {keys[i]: found[i] for i in indices}


def timing_rows(source, selected):
    _, keys, fixed20 = _frame_lists()
    with _source_path(source).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    names = {"R_full", selected}
    wanted = {(name, run, i) for name in names for run in (1, 2, 3) for i in fixed20}
    found = {}
    for row in rows:
        if row.get("variant") not in names:
            continue
        key = row["variant"], int(row["run"]), int(row["frame_index"])
        if key not in wanted or key in found or row.get("frame_key") != keys[key[2]]:
            raise RuntimeError(f"Invalid existing timing row: {source}, {key}")
        ms = float(row["total_ms"])
        if not np.isfinite(ms) or ms <= 0:
            raise ValueError(f"Invalid total time: {key}")
        found[key] = row
    if set(found) != wanted:
        raise RuntimeError(f"Incomplete paired timing: {len(found)}/{len(wanted)}")
    return found, fixed20


def existing_frame_groups(old, new):
    """Read metadata for the same VAL200 only; do not evaluate any pose."""
    base = WORK.parent / "research_pose_v06_20260928/inputs/067/validation"
    expected = set(old)
    groups = {name: [] for name in ("bbox_lt220", "bbox_220_399", "bbox_ge400",
                                    "observed_le3", "missing", "extra")}
    seen = {name: set() for name in ("observations", "hidden_gt", "error_lineage")}
    for chunk in sorted(base.glob("chunk_*")):
        for source in seen:
            path = chunk / f"{source}.jsonl"
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = row.get("frame_key")
                    if key not in expected:
                        continue
                    if key in seen[source]:
                        raise RuntimeError(f"Duplicate existing metadata: {source}, {key}")
                    seen[source].add(key)
                    if source == "hidden_gt":
                        bbox = row["scene"]["cube_bbox"]
                        short = min(float(bbox[2]), float(bbox[3]))
                        group = "bbox_lt220" if short < 220 else (
                            "bbox_220_399" if short < 400 else "bbox_ge400")
                        groups[group].append(key)
                    elif source == "observations":
                        count = sum(len(points) for roi in row.get("observed_rois", [])
                                    for points in roi.get("points", {}).values())
                        if count <= 3:
                            groups["observed_le3"].append(key)
                    else:
                        kinds = row["kinds"]
                        if any(kinds[k]["missing_indices"] for k in ("center", "vertex")):
                            groups["missing"].append(key)
                        if any(kinds[k]["extras"] for k in ("center", "vertex")):
                            groups["extra"].append(key)
    if any(keys != expected for keys in seen.values()):
        raise RuntimeError("Existing VAL200 metadata is incomplete")
    return {name: dict(n=len(keys), baseline=sum(old[k] for k in keys),
                       selected=sum(new[k] for k in keys))
            for name, keys in groups.items()}


def summarize():
    selected, comparison, _, accepted = inputs()
    name = selected["name"]
    baseline = comparison["baseline"]
    chosen = next((r for r in comparison.get("candidates", []) if r["name"] == name), baseline)
    old = quality_flags(baseline["quality_source"], "R_full")
    new = quality_flags(chosen["quality_source"], name)
    if sum(new.values()) != int(accepted["top16"]):
        raise RuntimeError("Accepted quality differs from existing rows")
    records, fixed20 = timing_rows(chosen["timing_source"], name)
    rounds = [float(np.percentile([float(records[name, run, i]["total_ms"])
        for i in fixed20], 95)) for run in (1, 2, 3)]
    if not np.allclose(rounds, accepted["p95_ms_by_round"], rtol=0, atol=1e-4):
        raise RuntimeError("Accepted p95 differs from existing CSV")
    samples = [float(records[name, run, i]["total_ms"])
               for run in (1, 2, 3) for i in fixed20]
    result = dict(dataset="val200", frames=200, selected=name,
        selected_top16=sum(new.values()), baseline_top16=sum(old.values()), threshold=151,
        quality_pass=sum(new.values()) >= 151, p50_ms=float(np.median(samples)),
        p95_ms_by_round=rounds, under_100ms=all(x < 100 for x in rounds),
        at_most_180ms=all(x <= 180 for x in rounds), timing_n_per_round=20,
        timing_rounds=3, gained=sorted(k for k in new if new[k] and not old[k]),
        lost=sorted(k for k in new if old[k] and not new[k]),
        groups=existing_frame_groups(old, new),
        coordinate_pass=accepted.get("coordinate_pass"),
        research_candidate=accepted.get("research_candidate", False),
        sources=dict(quality=str(_source_path(chosen["quality_source"])),
                     timing=str(_source_path(chosen["timing_source"]))),
        limitation="同一开发集VAL200；尚无新数据独立验证")
    write_json(ART / "acceptance.json", result)
    write_json(WORK / "acceptance.json", result)
    status("summarized", selected=name, next_step="plots and report")
    return result


def report():
    result = read_json(ART / "acceptance.json")
    if not (ART / "figures/manifest.json").is_file():
        raise RuntimeError("Source-backed figures are required before report")
    stage1 = read_json(WORK / "artifacts/071/comparison.json")
    diagnosis_file = WORK / "artifacts/072/decision_073_074.json"
    diagnosis = read_json(diagnosis_file) if diagnosis_file.is_file() else {}
    training_file = WORK / "artifacts/074/STATUS.json"
    training = read_json(training_file) if training_file.is_file() else {}
    audit_file = ART / "process_audit.json"
    audit = read_json(audit_file) if audit_file.is_file() else {}
    phase3_file = WORK / "artifacts/073/validation_candidates.json"
    phase3 = read_json(phase3_file) if phase3_file.is_file() else {}
    by_name = {row["name"]: row for row in phase3.get("candidates", [])}
    index = {}
    for phase in range(71, 77):
        folder = WORK / f"artifacts/{phase:03d}"
        source = folder / "STATUS.json"
        index[f"{phase:03d}"] = dict(
            status=read_json(source).get("status") if source.is_file() else "missing",
            status_file=str(source) if source.is_file() else None,
            report=str(folder / "REPORT.md") if (folder / "REPORT.md").is_file() else None)
    index["076"]["status"] = "complete"
    index["076"]["report"] = str(ART / "REPORT.md")
    write_json(ART / "status_index.json", index)
    write_json(WORK / "status_index.json", index)
    q = stage1["quality"]
    t = stage1["timing20"]
    lines = ["# v0.7 最终研究报告", "",
        f"固定200帧上，{result['selected']}的Top-16成功数为{result['selected_top16']}/200；"
        f"至少151/200的要求{'达到' if result['quality_pass'] else '未达到'}。",
        "同一20帧预热后三轮整帧p95为" +
        "、".join(f"{x:.2f} ms" for x in result["p95_ms_by_round"]) + "。",
        f"最终小于100 ms目标{'达到' if result['under_100ms'] else '未达到'}；"
        f"180 ms中间目标{'达到' if result['at_most_180ms'] else '未达到'}。",
        f"坐标一致性检查：{result['coordinate_pass']}。", "",
        "## 速度与正确率", "",
        f"完整调整{q['R_full']['top16']}/200；缩短调整{q['R_short']['top16']}/200；"
        f"小模型加缩短调整{q['M_short']['top16']}/200。",
        "三者整帧p95依次为" + "、".join(f"{t[n]['p95_ms']:.2f} ms"
            for n in ("R_full", "R_short", "M_short")) + "。",
        ("M4与M2在这次记录中的p95中位数分别约为"
         f"{float(by_name['M4']['p95_ms']):.2f} ms和"
         f"{float(by_name['M2']['p95_ms']):.2f} ms；"
         "名义差约1.5 ms，计时发生在不同空闲时段，不能据此断言M4稳定更快。")
        if "M4" in by_name and "M2" in by_name else
        "M4与M2的详细速度比较见artifacts/073/REPORT.md。",
        f"最终方案相对完整调整新增{len(result['gained'])}帧成功、"
        f"失去{len(result['lost'])}帧成功。", "",
        (f"大框（短边至少400 px）成功{result['groups']['bbox_ge400']['selected']}/"
         f"{result['groups']['bbox_ge400']['n']}；观测点不超过3个成功"
         f"{result['groups']['observed_le3']['selected']}/"
         f"{result['groups']['observed_le3']['n']}。")
        if result.get("groups") else "分组资料未记录。",
        "## 诊断和训练", "",
        f"072详细检查{len(diagnosis.get('selected_frame_keys', []))}帧；"
        "原因统计仅适用于这些被检查的帧。",
        f"其中短调整可能不足{diagnosis.get('cause_counts', {}).get('insufficient_short_refinement', '未记录')}帧。",
        f"074训练状态：{training.get('status', '未记录')}。", "",
        "本轮只在同一固定开发集上比较，未做新数据独立复核。",
        (f"进程核查时可见Python进程{audit['python_process_count']}个；"
         "Windows拒绝读取全部进程的命令行，详见artifacts/076/process_audit.json。")
        if audit else "进程核查尚未记录。",
        "逐帧来源、配对计时、图表和阶段状态见artifacts/076。",
        "研究结果不改变正式部署方案。"]
    content = "\n".join(lines) + "\n"
    (WORK / "FINAL_REPORT.md").write_text(content, encoding="utf-8")
    (ART / "REPORT.md").write_text(content, encoding="utf-8")
    runbook = ["# v0.7 研究运行说明", "",
        f"工作目录：`{WORK}`。", f"Python：`{sys.executable}`。",
        f"总入口：`{WORK / 'run_v07.cmd'} run_all`。",
        "单阶段入口：在工作目录执行 `python -m pose_v07.run phase071` 至 `phase076`。",
        "076只读取075冻结结果与已有071/072记录；重复运行会重新生成报告。",
        "质量只在固定VAL200评分；已有完整结果直接复用，中断只补缺失帧。",
        f"质量来源：`{result['sources']['quality']}`。",
        f"计时来源：`{result['sources']['timing']}`。",
        f"066参考目录：`{WORK.parent / 'research_pose_v06_20260928'}`；研究命令见其run_066.cmd。",
        "本流程不改变正式部署指向。", ""]
    (WORK / "RUNBOOK.md").write_text("\n".join(runbook), encoding="utf-8")
    status("complete", selected=result["selected"], frames=200)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("step", nargs="?", choices=("summary", "plots", "report", "all"),
                        default="all")
    args = parser.parse_args(argv)
    ART.mkdir(parents=True, exist_ok=True)
    with (ART / "commands.txt").open("a", encoding="utf-8") as stream:
        stream.write(" ".join(sys.argv if argv is None else ["phase076", *argv]) + "\n")
    if args.step in ("summary", "all"):
        summarize()
    if args.step in ("plots", "all"):
        from .phase076_plot import plots
        plots()
    if args.step in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
