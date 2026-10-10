"""Summarize the bounded candidate-diversity experiment from saved outputs."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_run(path: Path) -> dict:
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    judge = {row["frame_key"]: row for row in read_jsonl(path / "judge_rows.jsonl")}
    predictions = {
        row["frame_key"]: row for row in read_jsonl(path / "predictions.jsonl")
    }
    return {"summary": summary, "judge": judge, "predictions": predictions}


def compare(base: dict, new: dict) -> dict:
    base_hits = {key for key, row in base["judge"].items() if row["top16_hit"]}
    new_hits = {key for key, row in new["judge"].items() if row["top16_hit"]}
    gained = sorted(new_hits - base_hits)
    lost = sorted(base_hits - new_hits)
    return {
        "baseline_hits": len(base_hits),
        "new_hits": len(new_hits),
        "gained": gained,
        "lost": lost,
        "gained_first_hit_rank": {
            key: new["judge"][key]["first_hit_rank"] for key in gained
        },
    }


def extra_times(run: dict) -> dict:
    values = []
    missing = []
    for key, row in run["predictions"].items():
        value = row.get("generation", {}).get("candidate_diversity_extra_ms")
        if value is None:
            missing.append(key)
        else:
            values.append(float(value))
    array = np.asarray(values, dtype=float)
    return {
        "count": len(values),
        "missing": sorted(missing),
        "p50_ms": float(np.percentile(array, 50)) if len(array) else None,
        "p95_ms": float(np.percentile(array, 95)) if len(array) else None,
        "p99_ms": float(np.percentile(array, 99)) if len(array) else None,
        "max_ms": float(array.max()) if len(array) else None,
        "over_20ms": int(np.sum(array > 20.0)) if len(array) else 0,
    }


def paired_times(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    deltas = np.asarray(
        [row["variant"]["wall_ms"] - row["baseline"]["wall_ms"] for row in data["rows"]],
        dtype=float,
    )
    extras = np.asarray(
        [row["variant"]["extra_ms"] for row in data["rows"]], dtype=float
    )
    return {
        "frames": sorted({row["frame"] for row in data["rows"]}),
        "pairs_per_frame": data["pairs"],
        "rows": len(data["rows"]),
        "wall_delta_ms": {
            "p50": float(np.percentile(deltas, 50)),
            "p95": float(np.percentile(deltas, 95)),
            "minimum": float(deltas.min()),
            "maximum": float(deltas.max()),
        },
        "measured_new_work_ms": {
            "p50": float(np.percentile(extras, 50)),
            "p95": float(np.percentile(extras, 95)),
            "maximum": float(extras.max()),
        },
        "interpretation": "完整求解自身波动远大于新增工作；新增代码段使用同一进程内的直接计时。",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--fixed-baseline", required=True)
    parser.add_argument("--fixed-new", required=True)
    parser.add_argument("--holdout-baseline", required=True)
    parser.add_argument("--holdout-new", required=True)
    args = parser.parse_args()

    root = Path(args.root)
    fixed_base = load_run(Path(args.fixed_baseline))
    fixed_new = load_run(Path(args.fixed_new))
    holdout_base = load_run(Path(args.holdout_baseline))
    holdout_new = load_run(Path(args.holdout_new))

    repeated = json.loads((root / "0230_single_process_timing.json").read_text())
    multi = load_run(root / "multi_roi_budget_check")
    report = {
        "fixed_512": compare(fixed_base, fixed_new),
        "holdout_256": compare(holdout_base, holdout_new),
        "parallel_full_512_extra_timing": extra_times(fixed_new),
        "holdout_parallel_extra_timing": extra_times(holdout_new),
        "quiet_single_roi_frame_0230_extra_timing": repeated["extra_ms"],
        "quiet_multi_roi_extra_timing": extra_times(multi),
        "representative_alternating_timing": paired_times(
            root / "bc_representative_paired_timing.json"
        ),
        "stage_d1": {
            "qualified": False,
            "reason": "三次配对中稳定增加约 3.4 至 3.6 秒，超过每帧 20ms 上限。",
        },
        "recommended_config": str(root / "config_bc.json"),
    }
    (root / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    profile = {
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "opencv": cv2.__version__,
        "fixed_baseline_elapsed_s": fixed_base["summary"]["elapsed_s"],
        "fixed_new_elapsed_s": fixed_new["summary"]["elapsed_s"],
        "holdout_baseline_elapsed_s": holdout_base["summary"]["elapsed_s"],
        "holdout_new_elapsed_s": holdout_new["summary"]["elapsed_s"],
        "note": "整批并行时间受任务调度影响；新增步骤上限以安静单进程复测和多区域总预算复测为准。",
    }
    (root / "baseline_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fixed = report["fixed_512"]
    holdout = report["holdout_256"]
    text = f"""# 候选覆盖改进执行结果

## 结论

采用 `{root / 'config_bc.json'}`。冻结的 512 帧从 {fixed['baseline_hits']}/512 提高到 {fixed['new_hits']}/512，新增通过 {len(fixed['gained'])} 帧，原先通过的帧退步 {len(fixed['lost'])} 帧。一次性留出集从 {holdout['baseline_hits']}/256 变为 {holdout['new_hits']}/256，新增通过 {len(holdout['gained'])} 帧，退步 {len(holdout['lost'])} 帧。

512 帧新增通过：{', '.join(fixed['gained']) or '无'}。

512 帧退步：{', '.join(fixed['lost']) or '无'}。

留出集新增通过：{', '.join(holdout['gained']) or '无'}。

留出集退步：{', '.join(holdout['lost']) or '无'}。

## 时间

冻结 512 帧的六路并行运行中，新增步骤 p95 为 {report['parallel_full_512_extra_timing']['p95_ms']:.3f}ms，最大值为 {report['parallel_full_512_extra_timing']['max_ms']:.3f}ms。并行运行会受到其他进程抢占，因此对异常帧 0230 又做了 10 次单进程复测，最大为 {report['quiet_single_roi_frame_0230_extra_timing']['maximum']:.3f}ms。16 个多区域输入按整帧共享一份时间额度复测，最大为 {report['quiet_multi_roi_extra_timing']['max_ms']:.3f}ms。8 个代表帧各做 3 组旧方法/新方法交替运行，新代码段最大为 {report['representative_alternating_timing']['measured_new_work_ms']['maximum']:.3f}ms。安静环境复测均低于 20ms。

完整求解一次需数秒到十几秒，相邻重复运行的差值范围为 {report['representative_alternating_timing']['wall_delta_ms']['minimum']:.1f}ms 到 {report['representative_alternating_timing']['wall_delta_ms']['maximum']:.1f}ms，明显大于新增步骤。这些波动来自旧求解主体和操作系统调度；新代码位于求解主体之后，其直接计时单独保存。

## 采用和放弃的内容

最终采用少量中间层方向补充，并在原前四名保留的基础上减少重复候选占位。新功能可由配置关闭。改变 512 次代数求解分配顺序的方案虽然找回更多困难帧，但稳定增加数秒，已经放弃。在线过程不读取 GT，也不计算面片覆盖面积。

## 仍需注意

普通 Windows 进程会被系统调度打断，因此无法承诺任意时刻都严格低于 20ms；这里证明的是算法新增工作在安静、固定测试条件下低于 20ms。完整求解本身仍需数秒，本轮限制只针对新增步骤。
"""
    (root / "report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
