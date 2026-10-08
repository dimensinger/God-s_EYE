"""One contact sheet for the 19 failures after candidate visibility repair."""
from __future__ import annotations

import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from tools.pose_joint_error.plot_all_continuous_failures import (
    RUN,
    make_figure,
    read_jsonl,
)
from tools.pose_joint_error.reevaluate_four_conditions import coverage_score
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction


SOURCE = RUN / "p6/visibility_full512_v1"
OUT = RUN / "figures/visibility19_failures_v1"


def index_jsonl(path: Path) -> dict[str, dict]:
    return {row["frame_key"]: row for row in read_jsonl(path)}


def measure(task: tuple[dict, dict, dict]) -> dict:
    judge, gt_record, prediction = task
    scene = scene_from_gt(gt_record["scene"])
    eval_ids = [
        ident for ident in scene.gt_render.visible_physical_ids
        if scene.gt_render.regions_by_physical_id[ident].view_angle_deg < 80.0 - 1e-10
    ]
    judge_by_id = {row["candidate_id"]: row for row in judge["candidates"]}
    candidates = []
    for candidate in sorted(prediction["candidates"], key=lambda row: row["rank"]):
        _, rendered = render_prediction(scene, candidate, scale=1)
        if rendered.status.value != "OK":
            raise ValueError(f"invalid render: {judge['frame_key']} rank {candidate['rank']}")
        coverage = coverage_score(scene.gt_render, rendered, eval_ids)
        stored = judge_by_id[candidate["candidate_id"]]
        row = {
            **stored,
            **coverage,
            "candidate_id": candidate["candidate_id"],
            "rank": candidate["rank"],
        }
        row["pass_all"] = bool(row["bbox_pass"] and row["coverage_pass"])
        if row["pass_all"]:
            raise AssertionError("failure frame contains a passing candidate")
        candidates.append(row)
    return {
        "frame_key": judge["frame_key"],
        "candidate_count": len(candidates),
        "candidates": candidates,
    }


def selection_key(candidate: dict) -> tuple:
    passed = int(candidate["bbox_pass"]) + int(candidate["coverage_pass"])
    excess = (
        max(0.0, abs(candidate["bbox_relative_difference"]) / 0.05 - 1.0)
        + max(0.0, (0.50 - candidate["min_coverage"]) / 0.50)
    )
    return passed, -excess, -int(candidate["rank"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((SOURCE / "comparison_summary.json").read_text(encoding="utf-8"))
    failure_keys = sorted(summary["failures"])
    assert len(failure_keys) == 19 and len(set(failure_keys)) == 19

    gt = index_jsonl(RUN / "p2/confirmation/J_observed_replacements_v1/hidden_gt.jsonl")
    observations = index_jsonl(
        RUN / "p2/confirmation/J_observed_replacements_v1/observations.jsonl"
    )
    predictions = index_jsonl(SOURCE / "predictions.jsonl")
    judges = index_jsonl(SOURCE / "judge_rows.jsonl")

    tasks = [(judges[key], gt[key], predictions[key]) for key in failure_keys]
    measured = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for row in pool.map(measure, tasks):
            measured.append(row)
            print(f"Measured {len(measured)}/19", flush=True)
    assert [row["frame_key"] for row in measured] == failure_keys
    (OUT / "diagnostic_metrics.json").write_text(
        json.dumps(measured, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    tile_w, tile_h, header = 2400, 732, 220
    sheet_rows = 10
    sheet = Image.new("RGB", (tile_w * 2, tile_h * sheet_rows + header), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 30)
    heading = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 48)
    draw.text((35, 15), "候选可见性修正后：19 个未通过帧 / 512 帧", font=heading, fill="#111111")
    draw.text(
        (35, 85),
        "现行标准：框面积相对差 ≤5%；最差面片覆盖 ≥50%。覆盖 = 连续投影相交面积 / GT面片面积。",
        font=font,
        fill="#222222",
    )
    draw.text(
        (35, 132),
        "每帧展示满足两项条件数量最多的候选；同分时取超限较小者，再按原排名。选择使用GT，仅供失败诊断。",
        font=font,
        fill="#222222",
    )
    draw.text(
        (35, 176),
        "蓝色实线：GT；橙色虚线：预测；绿色空心圆：观测中心；紫色空心三角：观测顶点。近侧视 ≥80° 的GT面片免检。",
        font=font,
        fill="#222222",
    )

    manifest = []
    for index, row in enumerate(measured):
        key = row["frame_key"]
        number = key.split(":")[1]
        selected = max(row["candidates"], key=selection_key)
        pairs = [dict(pair, iou=pair["coverage"]) for pair in selected["pairs"]]
        worst = min(pairs, key=lambda pair: pair["coverage"])
        display = {
            **row,
            "candidates": [dict(selected, min_iou=selected["min_coverage"], pairs=pairs)],
        }
        fig, _ = make_figure(
            display,
            gt[key],
            observations[key],
            predictions[key],
            highlight_pair=worst,
        )
        axes = fig.axes
        status = lambda field: "通过" if selected[field] else "未通过"
        fig.suptitle(
            f"帧 {number} | 候选排名 {selected['rank']} / {row['candidate_count']}\n"
            f"框面积差 {selected['bbox_relative_difference'] * 100:+.2f}%：{status('bbox_pass')}   "
            f"最差覆盖 {selected['min_coverage'] * 100:.2f}%：{status('coverage_pass')}",
            fontsize=14,
            fontweight="bold",
        )
        axes[0].set_title("GT（真实状态）", fontsize=12)
        axes[1].set_title("预测 + 观测点", fontsize=12)
        axes[2].set_title("GT与预测叠加", fontsize=12)
        axes[3].set_title(
            f"最差面片放大\n覆盖 {worst['coverage'] * 100:.2f}%（要求 ≥50%）",
            fontsize=12,
        )
        axes[2].set_xlabel(
            f"最差面片GT面积 {worst['gt_area']:.3f}，相交面积 {worst['intersection_area']:.3f}，"
            f"侧视角 {worst['gt_angle_deg']:.2f}°；候选匹配已排除背面点和被转动层遮挡的点",
            fontsize=7.5,
            labelpad=4,
        )
        for legend in list(fig.legends):
            legend.remove()

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=120)
        plt.close(fig)
        buffer.seek(0)
        with Image.open(buffer) as tile:
            assert tile.size == (tile_w, tile_h), tile.size
            sheet.paste(
                tile.convert("RGB"),
                ((index % 2) * tile_w, (index // 2) * tile_h + header),
            )
        buffer.close()
        manifest.append({
            "frame_key": key,
            "candidate_id": selected["candidate_id"],
            "rank": selected["rank"],
            "bbox_relative_difference": selected["bbox_relative_difference"],
            "minimum_coverage": selected["min_coverage"],
            "row": index // 2 + 1,
            "column": index % 2 + 1,
        })
        print(f"Drawn {index + 1}/19: {number}", flush=True)

    draw = ImageDraw.Draw(sheet)
    for row_index in range(sheet_rows):
        y = header + row_index * tile_h
        draw.line((0, y, tile_w * 2, y), fill="#888888", width=3)
    draw.line((tile_w, header, tile_w, sheet.height), fill="#888888", width=3)
    draw.text(
        (tile_w + 40, header + 9 * tile_h + 60),
        "以上已包含全部19帧；此格留空。",
        font=font,
        fill="#555555",
    )

    output_path = OUT / "all_19_visibility_failures_super.png"
    sheet.save(output_path, dpi=(120, 120))
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "README.md").write_text(
        "本图展示候选可见性修正后仍未通过的全部19帧。每帧依次显示GT、预测与观测点、叠加、最差覆盖面片。\n\n"
        "候选根据框面积和连续面片覆盖两项选择；角度和转动层不参与选择或判定。每个候选均补算全部面片覆盖，"
        "因此诊断候选可能与原Top16中的第一名不同。面积来自连续多边形，绘图分辨率不参与计算。没有生成逐帧图像。\n",
        encoding="utf-8",
    )
    with Image.open(output_path) as check:
        assert check.size == (4800, 7540)
        assert check.mode == "RGB"
        check.verify()
    assert len(manifest) == 19 and len({item["frame_key"] for item in manifest}) == 19
    print(json.dumps({
        "path": str(output_path),
        "size": list(sheet.size),
        "frames": len(manifest),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
