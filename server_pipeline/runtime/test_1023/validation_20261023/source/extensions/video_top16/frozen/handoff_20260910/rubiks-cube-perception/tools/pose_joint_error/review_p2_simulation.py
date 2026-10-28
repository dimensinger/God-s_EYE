from __future__ import print_function
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("C0", "L", "LF", "LM", "J_empirical_v1")


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def point_count(row):
    return len(row.get("vertices_xy", [])) + len(row.get("centers_xy", []))


def roi_sqrt_area(row):
    roi = row.get("observed_roi_xyxy")
    if not roi:
        return None
    return math.sqrt(max(roi[2] - roi[0], 0) * max(roi[3] - roi[1], 0))
def real_scale_values(frames, split):
    values = []
    for frame in frames:
        if frame.get("split") != split:
            continue
        for instance in frame.get("instances", []):
            roi = instance.get("roi")
            if roi and instance.get("association_relation") == "ASSOCIATED":
                values.append(math.sqrt(float(roi["width"]) * float(roi["height"])))
    return values


def residual_magnitudes(point_rows, split):
    values = []
    for row in point_rows:
        if row.get("split") != split or row.get("event_type") != "MATCHED_20PX":
            continue
        residual = row.get("residual_full_px")
        if residual is not None:
            values.append(float(np.linalg.norm(np.asarray(residual, float))))
    return values


def quantiles(values):
    if not values:
        return {}
    a = np.asarray(values, float)
    return {
        "n": int(len(a)),
        "min": float(np.min(a)),
        "p05": float(np.percentile(a, 5)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
    }


def paired_position_residuals(c0_rows, l_rows):
    values = []
    for c0, lrow in zip(c0_rows, l_rows):
        for key in ("center_observations", "vertex_observations"):
            a = c0[key]
            b = lrow[key]
            if len(a) != len(b):
                continue
            for pa, pb in zip(a, b):
                values.append(float(np.linalg.norm(
                    np.asarray(pb["xy_full"], float)
                    - np.asarray(pa["xy_full"], float))))
    return values
def draw_group_atlas(out_dir, group, c0_rows, rows, migrations, limit=12):
    selected = list(range(min(limit, len(rows))))
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    axes = axes.reshape(-1)
    for ax, index in zip(axes, selected):
        base = c0_rows[index]
        row = rows[index]
        for point in base.get("center_observations", []):
            x, y = point["xy_full"]
            ax.scatter([x], [y], marker="o", facecolors="none", s=45, linewidths=1)
        for point in base.get("vertex_observations", []):
            x, y = point["xy_full"]
            ax.scatter([x], [y], marker="x", s=35, linewidths=1)
        for point in row.get("center_observations", []):
            x, y = point["xy_full"]
            ax.scatter([x], [y], marker="o", s=18)
        for point in row.get("vertex_observations", []):
            x, y = point["xy_full"]
            ax.scatter([x], [y], marker="x", s=28)
        roi = row.get("observed_roi_xyxy")
        if roi:
            ax.add_patch(Rectangle(
                (roi[0], roi[1]), roi[2]-roi[0], roi[3]-roi[1],
                fill=False, linewidth=1.2))
        meta = migrations[index]
        ax.set_title(
            "%s #%d\nvideo %s | sqrtROI %.0f\nsupp %d, final bad %d" % (
                group, index, meta.get("source_video_id"),
                meta.get("target_roi_sqrt_area", float("nan")),
                len(meta.get("supplements", [])),
                meta.get("insufficient_count", 0)),
            fontsize=7)
        ax.set_xlim(0, row["image_size"][0])
        ax.set_ylim(row["image_size"][1], 0)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=6)
    for ax in axes[len(selected):]:
        ax.axis("off")
    fig.suptitle(
        "%s: hollow/weak = ideal C0; solid = disturbed observations" % group)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(str(out_dir / ("review_%s.%s" % (group, ext))),
                    bbox_inches="tight")
    plt.close(fig)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-id", default="20260922_run001")
    args = parser.parse_args()
    run = args.root.resolve() / "artifacts/pose_joint_error_v1" / args.run_id
    p1 = run / "p1"
    p2 = run / "p2"
    dev = p2 / "development"

    frames = read_jsonl(p1 / "frame_error_bank.jsonl")
    point_rows = read_jsonl(p1 / "point_error_bank.jsonl")
    migrations = read_jsonl(dev / "migration_rows.jsonl")
    obs = {g: read_jsonl(dev / g / "observations.jsonl") for g in GROUPS}

    figures = p2 / "figures"
    figures.mkdir(exist_ok=True)
    for group in GROUPS:
        draw_group_atlas(figures, group, obs["C0"], obs[group], migrations)

    real_residual = residual_magnitudes(point_rows, "development")
    sim_residual = paired_position_residuals(obs["C0"], obs["L"])
    real_scales = real_scale_values(frames, "development")
    sim_scales = [x for x in (roi_sqrt_area(r) for r in obs["C0"]) if x is not None]
    scale_min = min(real_scales)
    scale_max = max(real_scales)
    outside_scale = [x for x in sim_scales if x < scale_min or x > scale_max]

    real_events = Counter()
    for row in point_rows:
        if row.get("split") == "development":
            real_events[row["event_type"]] += 1
    c0_counts = [point_count(r) for r in obs["C0"]]
    lf_counts = [point_count(r) for r in obs["LF"]]
    lm_counts = [point_count(r) for r in obs["LM"]]
    j_counts = [point_count(r) for r in obs["J_empirical_v1"]]
    direct_issues = Counter()
    final_bad = Counter()
    supplements = Counter()
    for row in migrations:
        for item in row.get("direct_correspondence_issues", []):
            direct_issues[item.get("reason")] += 1
        for item in row.get("final_insufficient", []):
            final_bad[item.get("kind")] += 1
        for item in row.get("supplements", []):
            supplements[item.get("kind")] += 1

    summary = {
        "development_scenes": len(migrations),
        "real_development": {
            "frames": sum(f.get("split") == "development" for f in frames),
            "point_events": dict(real_events),
            "position_residual_px": quantiles(real_residual),
            "roi_sqrt_area_px": quantiles(real_scales),
        },
        "simulation": {
            "position_residual_px": quantiles(sim_residual),
            "roi_sqrt_area_px": quantiles(sim_scales),
            "outside_real_scale_range": len(outside_scale),
            "outside_real_scale_fraction": (
                len(outside_scale) / len(sim_scales) if sim_scales else None),
            "C0_total_points": sum(c0_counts),
            "LF_extra_points": sum(max(0, a-b) for a, b in zip(lf_counts, c0_counts)),
            "LM_missing_points": sum(max(0, a-b) for a, b in zip(c0_counts, lm_counts)),
            "J_total_points": sum(j_counts),
            "J_frames_count_changed_vs_C0": sum(a != b for a, b in zip(j_counts, c0_counts)),
            "direct_correspondence_issues": dict(direct_issues),
            "supplements_by_kind": dict(supplements),
            "final_insufficient_by_kind": dict(final_bad),
            "final_insufficient_total": sum(final_bad.values()),
            "target_points": sum(r["target_point_count"] for r in migrations),
        },
    }
    write_json(p2 / "distribution_checks.json", summary)

    lines = [
        "# P2 模拟检查",
        "",
        "开发几何：%d。" % len(migrations),
        "真实 development 位置残差像素分布：" +
        json.dumps(summary["real_development"]["position_residual_px"], ensure_ascii=False),
        "模拟 L 位置残差像素分布：" +
        json.dumps(summary["simulation"]["position_residual_px"], ensure_ascii=False),
        "真实 development ROI 尺度：" +
        json.dumps(summary["real_development"]["roi_sqrt_area_px"], ensure_ascii=False),
        "模拟 ROI 尺度：" +
        json.dumps(summary["simulation"]["roi_sqrt_area_px"], ensure_ascii=False),
        "模拟尺度落在真实 development 全范围之外：%d/%d。" % (
            len(outside_scale), len(sim_scales)),
        "",
        "真实 development 逐点事件：" +
        json.dumps(dict(real_events), ensure_ascii=False),
        "开发模拟 LF 新增点总数：%d；LM 删除点总数：%d；J 相对 C0 点数改变帧：%d。" % (
            summary["simulation"]["LF_extra_points"],
            summary["simulation"]["LM_missing_points"],
            summary["simulation"]["J_frames_count_changed_vs_C0"]),
        "直接同帧对应问题：" + json.dumps(dict(direct_issues), ensure_ascii=False),
        "按计划从同视频/同组补样：" + json.dumps(dict(supplements), ensure_ascii=False),
        "补样后仍超过 0.25 ROI 单位：" + json.dumps(dict(final_bad), ensure_ascii=False),
        "",
        "补样比例较高必须作为模拟限制保留；它表示单个真实帧常常没有覆盖模拟几何的全部可见点。",
        "尺度超出真实经验范围的几何必须在后续姿态结果中单列，不能与已覆盖尺度混成一个现实泛化结论。",
        "图册位于 p2/figures/，每组固定展示前12个开发几何；空心/弱标记为理想 C0，实标记为该组观测。",
    ]
    (p2 / "simulation_review.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
