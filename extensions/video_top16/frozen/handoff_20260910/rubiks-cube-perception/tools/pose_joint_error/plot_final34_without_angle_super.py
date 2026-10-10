"""Draw one contact sheet for the 34 failures after removing angle acceptance."""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from tools.pose_joint_error.plot_all_continuous_failures import (
    RUN,
    make_figure,
    read_jsonl,
)


SOURCE = RUN / "p6/middle_refined_full512_v1"
JUDGE = RUN / "p6/judge_without_angle_v1"
FULL_MEASUREMENTS = RUN / "figures/final47_four_condition_failures_v1/diagnostic_metrics.json"
OUT = RUN / "figures/final34_without_angle_failures_v1"
FIELDS = ("layer_pass", "bbox_pass", "coverage_pass")


def index_jsonl(path: Path) -> dict[str, dict]:
    return {row["frame_key"]: row for row in read_jsonl(path)}


def selection_key(candidate: dict) -> tuple:
    """Prefer most retained conditions, then least normalized excess, then rank."""
    passed = sum(bool(candidate.get(field)) for field in FIELDS)
    excess = (
        max(0.0, abs(candidate.get("bbox_relative_difference", 1e6)) / 0.05 - 1.0)
        + max(0.0, (0.50 - (candidate.get("min_coverage") or 0.0)) / 0.50)
    )
    return passed, -excess, -int(candidate["rank"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((JUDGE / "summary.json").read_text(encoding="utf-8"))
    failure_keys = sorted(summary["failures"])
    assert len(failure_keys) == 34 and len(set(failure_keys)) == 34

    measured = {
        row["frame_key"]: row
        for row in json.loads(FULL_MEASUREMENTS.read_text(encoding="utf-8"))
    }
    assert set(failure_keys).issubset(measured)
    gt = index_jsonl(RUN / "p2/confirmation/J_empirical_v1/hidden_gt.jsonl")
    observations = index_jsonl(RUN / "p2/confirmation/J_empirical_v1/observations.jsonl")
    predictions = index_jsonl(SOURCE / "predictions.jsonl")

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    tile_w, tile_h, header = 2400, 732, 220
    rows_count = 17
    sheet = Image.new("RGB", (tile_w * 2, tile_h * rows_count + header), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 30)
    heading = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc", 48)
    draw.text((35, 15), "取消角度限制后：34 个未通过帧 / 512 帧", font=heading, fill="#111111")
    draw.text(
        (35, 85),
        "现行标准：转动层一致；框面积相对差 ≤5%；最差面片覆盖 ≥50%。覆盖 = 连续投影相交面积 / GT面片面积。",
        font=font,
        fill="#222222",
    )
    draw.text(
        (35, 132),
        "每帧展示满足现行条件最多的候选；同分时取超限较小者，再按原排名。角度差仅供观察，不参与判定。",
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
    for index, key in enumerate(failure_keys):
        row = measured[key]
        number = key.split(":")[1]
        valid = [candidate for candidate in row["candidates"] if candidate.get("valid")]
        selected = max(valid, key=selection_key) if valid else None
        worst = None
        display = dict(row, candidates=[])
        if selected is not None:
            assert selected.get("pairs") and selected.get("min_coverage") is not None
            pairs = [dict(pair, iou=pair["coverage"]) for pair in selected["pairs"]]
            worst = min(pairs, key=lambda pair: pair["coverage"])
            display["candidates"] = [dict(selected, min_iou=selected["min_coverage"], pairs=pairs)]

        fig, _ = make_figure(
            display,
            gt[key],
            observations[key],
            predictions[key],
            highlight_pair=worst,
        )
        axes = fig.axes
        axes[0].set_title("GT（真实状态）", fontsize=12)
        if selected is None:
            fig.suptitle(
                f"帧 {number} | 未输出任何候选",
                fontsize=16,
                fontweight="bold",
                color="#A03020",
            )
            axes[1].set_title("预测：无候选", fontsize=12)
            axes[2].set_title("无预测可叠加", fontsize=12)
            axes[3].set_title("无面片可比较", fontsize=12)
            point_count = len(observations[key].get("centers_xy", [])) + len(
                observations[key].get("vertices_xy", [])
            )
            axes[2].set_xlabel(f"观测点数 {point_count}", fontsize=10)
        else:
            status = lambda field: "通过" if selected[field] else "未通过"
            fig.suptitle(
                f"帧 {number} | 候选排名 {selected['rank']} / {row['candidate_count']}\n"
                f"转动层：{status('layer_pass')}   "
                f"框面积差 {selected['bbox_relative_difference'] * 100:+.2f}%：{status('bbox_pass')}   "
                f"最差覆盖 {selected['min_coverage'] * 100:.2f}%：{status('coverage_pass')}   "
                f"角度差 {selected['max_angle_error_deg']:.2f}°（仅供观察）",
                fontsize=13,
                fontweight="bold",
            )
            axes[1].set_title("预测 + 观测点", fontsize=12)
            axes[2].set_title("GT与预测叠加", fontsize=12)
            axes[3].set_title(
                f"最差面片放大\n覆盖 {worst['coverage'] * 100:.2f}%（要求 ≥50%）",
                fontsize=12,
            )
            angles = lambda values: ", ".join(f"{value:.2f}°" for value in values)
            axes[2].set_xlabel(
                f"统一坐标后：GT {selected['gt_axis']} ({angles(selected['gt_angles_deg'])})；"
                f"预测 {selected['mapped_pred_axis']} ({angles(selected['aligned_pred_angles_deg'])})；"
                f"最差面片GT面积 {worst['gt_area']:.3f}，相交面积 {worst['intersection_area']:.3f}，"
                f"侧视角 {worst['gt_angle_deg']:.2f}°",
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
            "candidate_id": None if selected is None else selected["candidate_id"],
            "rank": None if selected is None else selected["rank"],
            "row": index // 2 + 1,
            "column": index % 2 + 1,
        })
        print(f"Drawn {index + 1}/34: {number}", flush=True)

    draw = ImageDraw.Draw(sheet)
    for row_index in range(rows_count):
        y = header + row_index * tile_h
        draw.line((0, y, tile_w * 2, y), fill="#888888", width=3)
    draw.line((tile_w, header, tile_w, sheet.height), fill="#888888", width=3)
    output_path = OUT / "all_34_failures_without_angle_super.png"
    sheet.save(output_path, dpi=(120, 120))
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT / "README.md").write_text(
        "本图展示取消角度差限制后，仍未通过的全部34帧。每帧依次显示GT、预测与观测点、叠加、最差覆盖面片。\n\n"
        "展示候选根据转动层、框面积和面片覆盖三项选择。角度差保留为参考信息，不参与选择或通过判定。"
        "面积来自连续多边形；绘图分辨率不参与计算。3个无候选帧明确保留。没有生成逐帧图像。\n",
        encoding="utf-8",
    )
    with Image.open(output_path) as check:
        assert check.size == (4800, 12664)
        assert check.mode == "RGB"
        check.verify()
    assert len(manifest) == 34
    assert sum(item["candidate_id"] is None for item in manifest) == 3
    print(json.dumps({
        "path": str(output_path),
        "size": list(sheet.size),
        "frames": len(manifest),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
