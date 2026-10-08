"""Summarize the BC pose baseline on the realistic 500-frame set."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def matched_count(gt: np.ndarray, pred: np.ndarray, radius: float = 5.0) -> int:
    if not len(gt) or not len(pred):
        return 0
    distances = np.linalg.norm(gt[:, None, :] - pred[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(distances)
    return sum(float(distances[i, j]) <= radius for i, j in zip(rows, cols))


def rate_table(groups: dict[str, list[bool]]) -> dict:
    return {
        key: {"frames": len(values), "hits": sum(values), "hit_rate": sum(values) / len(values)}
        for key, values in sorted(groups.items()) if values
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    observations = {r["frame_key"]: r for r in read_jsonl(args.dataset / "observations.jsonl")}
    hidden = {r["frame_key"]: r for r in read_jsonl(args.dataset / "hidden_gt.jsonl")}
    lineage = {r["frame_key"]: r for r in read_jsonl(args.dataset / "error_lineage.jsonl")}
    predictions = {r["frame_key"]: r for r in read_jsonl(args.run / "predictions.jsonl")}
    judges = {r["frame_key"]: r for r in read_jsonl(args.run / "judge_rows.jsonl")}
    keys = sorted(observations)

    by_observed = defaultdict(list)
    by_gt = defaultdict(list)
    by_error_type = defaultdict(list)
    by_fn_count = defaultdict(list)
    by_fp_count = defaultdict(list)
    by_true20_type = defaultdict(list)
    candidate_counts = Counter()
    rank_counts = Counter()
    frame_rows = []
    times = []
    for key in keys:
        obs = observations[key]
        scene = hidden[key]["scene"]
        pred = predictions[key]
        judge = judges[key]
        hit = bool(judge["top16_hit"])
        fn = fp = gt_total = pred_total = 0
        for coordinates_key, visibility_key, observed_key in (
            ("centers_xy", "visible_centers", "centers_xy"),
            ("corners_xy", "visible_corners", "vertices_xy"),
        ):
            gt_xy = np.asarray(scene[coordinates_key], float)[np.asarray(scene[visibility_key], bool)].reshape(-1, 2)
            pred_xy = np.asarray(obs[observed_key], float).reshape(-1, 2)
            matched = matched_count(gt_xy, pred_xy)
            gt_total += len(gt_xy)
            pred_total += len(pred_xy)
            fn += len(gt_xy) - matched
            fp += len(pred_xy) - matched
        if fn and fp:
            error_type = "漏检和误检同时存在"
        elif fn:
            error_type = "只有漏检"
        elif fp:
            error_type = "只有误检"
        else:
            error_type = "5像素内点数完全对应"
        trace = lineage[key]
        true_missing = sum(len(trace["kinds"][kind]["missing_indices"]) for kind in ("center", "vertex"))
        true_extra = sum(len(trace["kinds"][kind]["extras"]) for kind in ("center", "vertex"))
        if true_missing and true_extra:
            true20_type = "真正漏检和额外点同时存在"
        elif true_missing:
            true20_type = "只有真正漏检"
        elif true_extra:
            true20_type = "只有额外点"
        else:
            true20_type = "只有位置偏差"
        candidates = len(pred.get("candidates", []))
        wall_ms = float(pred.get("frame_wall_ms", float("nan")))
        times.append(wall_ms)
        candidate_counts[candidates] += 1
        rank_counts[str(judge["first_hit_rank"]) if hit else "失败"] += 1
        by_observed[str(pred_total)].append(hit)
        by_gt[str(gt_total)].append(hit)
        by_error_type[error_type].append(hit)
        by_fn_count[str(fn)].append(hit)
        by_fp_count[str(fp)].append(hit)
        by_true20_type[true20_type].append(hit)
        frame_rows.append({
            "frame_key": key, "hit": hit, "first_hit_rank": judge["first_hit_rank"],
            "gt_points": gt_total, "observed_points": pred_total,
            "missing_5px": fn, "extra_5px": fp,
            "true_missing_20px": true_missing, "true_extra_20px": true_extra,
            "candidate_count": candidates, "frame_wall_ms": wall_ms,
        })

    hits = sum(r["hit"] for r in frame_rows)
    time_array = np.asarray(times, float)
    result = {
        "frames": len(frame_rows), "hits": hits, "hit_rate": hits / len(frame_rows),
        "failures": len(frame_rows) - hits,
        "top1_hits": rank_counts.get("1", 0),
        "first_hit_rank_histogram": dict(rank_counts),
        "candidate_count_histogram": dict(sorted(candidate_counts.items())),
        "zero_candidate_frames": [r["frame_key"] for r in frame_rows if r["candidate_count"] == 0],
        "by_observed_point_count": rate_table(by_observed),
        "by_gt_point_count": rate_table(by_gt),
        "by_5px_error_type": rate_table(by_error_type),
        "by_5px_missing_count": rate_table(by_fn_count),
        "by_5px_extra_count": rate_table(by_fp_count),
        "by_true_20px_error_type": rate_table(by_true20_type),
        "frame_wall_ms": {
            "mean": float(np.mean(time_array)), "p50": float(np.percentile(time_array, 50)),
            "p95": float(np.percentile(time_array, 95)), "p99": float(np.percentile(time_array, 99)),
            "max": float(np.max(time_array)),
        },
    }
    (args.run / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (args.run / "frame_analysis.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in frame_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    lines = [
        "# 真实误差500帧：姿态基线结果\n",
        f"- 通过：{hits}/500 = {hits / 5:.1f}%",
        f"- 失败：{500 - hits}/500",
        f"- 第1候选直接通过：{rank_counts.get('1', 0)}/500",
        f"- 没有候选的帧：{len(result['zero_candidate_frames'])}",
        f"- 总运行时间：{json.loads((args.run / 'summary.json').read_text())['elapsed_s']:.1f}秒（6进程）",
        f"- 单帧墙钟时间：p50 {result['frame_wall_ms']['p50']:.1f}ms，p95 {result['frame_wall_ms']['p95']:.1f}ms，最大 {result['frame_wall_ms']['max']:.1f}ms。\n",
        "## 按5像素错误类型\n",
    ]
    for name, row in result["by_5px_error_type"].items():
        lines.append(f"- {name}：{row['hits']}/{row['frames']} = {row['hit_rate']:.1%}")
    lines.append("\n## 按观测点数量\n")
    for name, row in result["by_observed_point_count"].items():
        lines.append(f"- {name}个点：{row['hits']}/{row['frames']} = {row['hit_rate']:.1%}")
    (args.run / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
