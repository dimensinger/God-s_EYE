"""Rejudge final Top16 using only bbox area and continuous GT coverage."""
from __future__ import annotations

import json
from pathlib import Path

from tools.pose_joint_error.reevaluate_four_conditions import RUN, read


SOURCE = RUN / "p6/middle_refined_full512_v1"
PREVIOUS = RUN / "p6/judge_without_angle_v1"
FULL_MEASUREMENTS = RUN / "figures/final47_four_condition_failures_v1/diagnostic_metrics.json"
OUT = RUN / "p6/judge_bbox_coverage_only_v1"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    previous = sorted(read(PREVIOUS / "rows.jsonl"), key=lambda row: row["frame_key"])
    fully_measured = {
        row["frame_key"]: row
        for row in json.loads(FULL_MEASUREMENTS.read_text(encoding="utf-8"))
    }
    assert len(previous) == 512 and len({row["frame_key"] for row in previous}) == 512

    rows = []
    for old in previous:
        if old["top16_hit"]:
            # A candidate satisfying the old, stricter rules is sufficient proof
            # of Top16 membership under the two retained rules. Its rank is a
            # known passing rank, though an earlier relaxed hit is not searched.
            rows.append({
                "frame_key": old["frame_key"],
                "candidate_count": old["candidate_count"],
                "old_top16_hit": True,
                "top16_hit": True,
                "known_hit_rank": old["first_hit_rank"],
                "exact_first_hit_rank": None,
                "newly_evaluated": False,
                "candidates": old["candidates"],
            })
            continue

        source = fully_measured[old["frame_key"]]
        candidates = []
        first = None
        for candidate in sorted(source["candidates"], key=lambda item: item["rank"]):
            item = dict(candidate)
            item["pass_all"] = bool(
                item.get("valid") and item.get("bbox_pass") and item.get("coverage_pass")
            )
            if first is None and item["pass_all"]:
                first = item["rank"]
            candidates.append(item)
        rows.append({
            "frame_key": old["frame_key"],
            "candidate_count": old["candidate_count"],
            "old_top16_hit": False,
            "top16_hit": first is not None,
            "known_hit_rank": first,
            "exact_first_hit_rank": first,
            "newly_evaluated": True,
            "candidates": candidates,
        })

    failures = [row for row in rows if not row["top16_hit"]]
    reasons = {"no_candidate": [], "bbox": [], "coverage": []}
    for row in failures:
        valid = [candidate for candidate in row["candidates"] if candidate.get("valid")]
        if not row["candidate_count"]:
            reason = "no_candidate"
        elif not any(candidate.get("bbox_pass") for candidate in valid):
            reason = "bbox"
        else:
            reason = "coverage"
        reasons[reason].append(row["frame_key"])

    old_hits = sum(row["old_top16_hit"] for row in rows)
    hits = sum(row["top16_hit"] for row in rows)
    summary = {
        "total": 512,
        "old_hits": old_hits,
        "hits": hits,
        "rate": hits / 512,
        "newly_passing": [
            row["frame_key"] for row in rows
            if row["top16_hit"] and not row["old_top16_hit"]
        ],
        "failures": [row["frame_key"] for row in failures],
        "failure_reasons": reasons,
        "rank_note": (
            "Exact first passing rank was recomputed for the 34 frames that failed the prior "
            "rules. The 478 prior hits retain a known passing rank; an earlier passing rank "
            "under the relaxed rules was not searched because it cannot change Top16 recall."
        ),
    }
    contract = {
        "source_candidates": str(SOURCE),
        "candidate_limit": 16,
        "angle_requirement": None,
        "layer_requirement": None,
        "bbox_rule": "abs(pred_bbox_area / GT_bbox_area - 1) <= 0.05",
        "coverage_rule": (
            "Every evaluated GT facelet must have continuous polygon intersection / GT area "
            ">= 0.50 under anonymous one-to-one matching; GT view angle >=80 degrees is exempt."
        ),
        "candidate_rule": "One saved candidate must satisfy both retained conditions.",
        "scope": "Evaluation only; candidate generation, candidate content and ranking unchanged.",
    }

    with (OUT / "rows.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    labels = {
        "no_candidate": "无候选",
        "bbox": "所有候选的框面积都不合格",
        "coverage": "存在框面积合格候选，但面片覆盖不足",
    }
    report = [
        "# 仅保留框面积与面片覆盖后的512帧复评",
        "",
        f"Top16通过：{old_hits}/512 → {hits}/512（{hits / 512:.2%}）。",
        f"新增通过{hits - old_hits}帧，剩余{len(failures)}帧。",
        "",
        "取消角度差和转动层一致两项要求。保留框面积相对差≤5%，以及每个受检GT面片覆盖≥50%。",
        "面片覆盖仍使用连续多边形相交面积/GT面积；近侧视≥80°的GT面片免检。",
        "同一个候选必须同时满足两项要求。候选生成和原排名没有改变。",
        "",
        "剩余失败：",
    ]
    for key, values in reasons.items():
        frames = ", ".join(value.split(":")[1] for value in values)
        report.append(f"- {labels[key]}：{len(values)}帧；{frames}")
    new_frames = ", ".join(
        value.split(":")[1] for value in summary["newly_passing"]
    )
    report.extend([
        "",
        f"新增通过：{new_frames}",
        "",
        "此次提高来自验收条件放宽；求解器和候选本身没有重新运行。",
    ])
    (OUT / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    assert hits == 483 and len(failures) == 29
    assert sum(len(values) for values in reasons.values()) == len(failures)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
