"""Compare annotated real cube pixel sizes with the fixed 5–20-side set.

There is no calibrated per-frame focal length or measured depth for the real
images. Apparent-distance curves are explicitly conditional proxies.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


WORK = Path(__file__).resolve().parents[2]
REAL = Path(
    "D:/Projects/other/GodsEye/artifacts/"
    "yolom_reverse_ablation_20260920/"
    "real3059_keypoint_spatial_20260921/per_cube.jsonl"
)
SYNTH = WORK / "inputs/standard500_d5_20_57mm/hidden_gt.jsonl"
OUT = WORK / "artifacts/pose_speedup_v041/20260927_real_scale_audit"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def percentile_summary(values):
    v = np.asarray(values, float)
    return {"min": float(v.min()), "p05": float(np.percentile(v, 5)),
            "p25": float(np.percentile(v, 25)), "median": float(np.median(v)),
            "p75": float(np.percentile(v, 75)), "p95": float(np.percentile(v, 95)),
            "max": float(v.max())}


def empirical_cdf(x):
    s = np.sort(np.asarray(x, float))
    return s, np.arange(1, len(s) + 1) / len(s)


def main():
    real = read_jsonl(REAL)
    synth = read_jsonl(SYNTH)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, record in enumerate(real):
        x0, y0, x1, y1 = map(float, record["gt_bbox_xyxy"])
        w, h = x1 - x0, y1 - y0
        iw, ih = map(float, record["image_size"])
        if min(w, h, iw, ih) <= 0:
            raise ValueError(f"invalid real rectangle {i}")
        factor = 720.0 / min(iw, ih)
        short = min(w, h) * factor
        rows.append(dict(
            domain="real", row_id=i, image=record["image"],
            image_width_px=iw, image_height_px=ih,
            bbox_width_native_px=w, bbox_height_native_px=h,
            bbox_short_native_px=min(w, h), bbox_area_native_px2=w*h,
            bbox_short_720_px=short, bbox_area_720_px2=w*h*factor*factor,
            true_distance_sides="", equivalent_distance_fx390_sides=390.0/short,
            equivalent_distance_fx900_sides=900.0/short,
            equivalent_distance_fx1600_sides=1600.0/short,
        ))
    for i, record in enumerate(synth):
        scene = record["scene"]
        w, h = map(float, scene["cube_bbox"][2:])
        iw, ih = map(float, (scene["width"], scene["height"]))
        factor = 720.0 / min(iw, ih)
        short = min(w, h) * factor
        rows.append(dict(
            domain="synthetic", row_id=i, image=record["frame_key"],
            image_width_px=iw, image_height_px=ih,
            bbox_width_native_px=w, bbox_height_native_px=h,
            bbox_short_native_px=min(w, h), bbox_area_native_px2=w*h,
            bbox_short_720_px=short, bbox_area_720_px2=w*h*factor*factor,
            true_distance_sides=float(np.linalg.norm(scene["tvec_gt"]) / 3.0),
            equivalent_distance_fx390_sides=390.0/short,
            equivalent_distance_fx900_sides="",
            equivalent_distance_fx1600_sides="",
        ))
    with (OUT / "cube_scale_rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    real_short = np.asarray([r["bbox_short_720_px"] for r in rows if r["domain"] == "real"])
    sim_short = np.asarray([r["bbox_short_720_px"] for r in rows if r["domain"] == "synthetic"])
    real_area = np.asarray([r["bbox_area_720_px2"] for r in rows if r["domain"] == "real"])
    sim_area = np.asarray([r["bbox_area_720_px2"] for r in rows if r["domain"] == "synthetic"])
    true_d = np.asarray([r["true_distance_sides"] for r in rows if r["domain"] == "synthetic"])
    equivalent = {f: f / real_short for f in (390, 900, 1600)}
    summary = dict(
        real_images=3059, real_instances=len(real), synthetic_frames=len(synth),
        image_size_counts={str(k): v for k, v in Counter(tuple(x["image_size"]) for x in real).items()},
        pixel_definition="axis-aligned annotated GT bbox, including background; not segmented cube area",
        normalization="bbox widths multiplied by 720/min(image_width,image_height); bbox areas by its square",
        real_bbox_short_native_px=percentile_summary([r["bbox_short_native_px"] for r in rows if r["domain"] == "real"]),
        real_bbox_area_native_px2=percentile_summary([r["bbox_area_native_px2"] for r in rows if r["domain"] == "real"]),
        real_bbox_short_720_px=percentile_summary(real_short),
        real_bbox_area_720_px2=percentile_summary(real_area),
        synthetic_bbox_short_720_px=percentile_summary(sim_short),
        synthetic_bbox_area_720_px2=percentile_summary(sim_area),
        synthetic_true_distance_sides=percentile_summary(true_d),
        real_equivalent_distance_sides={str(f): percentile_summary(v) for f, v in equivalent.items()},
        real_distance_status="unknown: no per-frame calibrated intrinsics or measured depth in these annotation records",
        equivalent_distance_definition="assumed focal length in 720px-normalized image / normalized bbox short side; front-facing scale proxy only",
    )
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    blue, orange, green, purple = "#0072B2", "#D55E00", "#009E73", "#88419D"
    with plt.rc_context({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white", "grid.color": "#DDDDDD"}):
        fig, ax = plt.subplots(2, 2, figsize=(14.5, 10.2), layout="constrained")
        a, b, c, d = ax.flat
        for values, name, color in ((real_short, f"Real GT (n={len(real_short)})", blue),
                                    (sim_short, f"Synthetic (n={len(sim_short)})", orange)):
            x, y = empirical_cdf(values)
            a.step(x, y, where="post", color=color, linewidth=2.5, label=name)
            a.axvline(np.median(values), color=color, linestyle="--", linewidth=1.2)
        a.set(xlabel="GT bbox shorter side (px, 720px image basis)",
              ylabel="Cumulative share", title="A  |  Apparent cube width")
        a.set_xlim(left=0); a.set_ylim(0, 1.02); a.grid(alpha=.6); a.legend(loc="lower right")

        edges = np.geomspace(256, 1_048_576, 18)
        for values, name, color in ((real_area, "Real GT", blue), (sim_area, "Synthetic", orange)):
            h, _ = np.histogram(values, bins=edges)
            b.stairs(h / len(values) * 100, edges=edges, color=color,
                     linewidth=2.0, label=name)
        b.set_xscale("log", base=2)
        b.set(xlabel="GT bbox area (px², 720px image basis; log₂ bins)",
              ylabel="Share in bin (%)", title="B  |  Bounding-box pixel area")
        b.set_ylim(bottom=0); b.grid(alpha=.6); b.legend()

        for f, color, style in ((390, green, "-"), (900, purple, "--"), (1600, "#555555", ":")):
            x, y = empirical_cdf(equivalent[f])
            c.step(x, y, where="post", color=color, linewidth=2.0,
                   linestyle=style, label=f"Real proxy, assumed f={f}px")
        x, y = empirical_cdf(true_d)
        c.step(x, y, where="post", color=orange, linewidth=2.5,
               label="Synthetic true distance")
        c.set(xlabel="Distance / 57mm cube side (real curves are proxies)",
              ylabel="Cumulative share", title="C  |  Distance depends on calibration")
        c.set_xlim(0, 22); c.set_ylim(0, 1.02); c.grid(alpha=.6); c.legend(loc="lower right", fontsize=9)

        d.axis("off")
        text = (
            "Observed in real images\n"
            f"  GT boxes: {len(real):,} in 3,059 images\n"
            f"  Median short side: {np.median(real_short):.0f} px\n"
            f"  5–95%: {np.percentile(real_short,5):.0f}–{np.percentile(real_short,95):.0f} px\n"
            f"  Median bbox area: {np.median(real_area):,.0f} px²\n\n"
            "New 5–20-side synthetic set\n"
            f"  Median short side: {np.median(sim_short):.0f} px\n"
            f"  5–95%: {np.percentile(sim_short,5):.0f}–{np.percentile(sim_short,95):.0f} px\n\n"
            f"Only {(real_short <= sim_short.max()).sum():,}/{len(real_short):,} real boxes\n"
            "fit inside the synthetic short-side range.\n\n"
            "Real distance is not measured.\n"
            "Panel C: equivalent distance = assumed f / bbox short side.\n"
            "Pose, turning layers and unknown focal length change this proxy.\n"
            "Box pixels include background; no cube mask was counted."
        )
        d.text(.03, .98, text, va="top", ha="left", fontsize=11,
               family="DejaVu Sans", linespacing=1.5,
               bbox=dict(boxstyle="round,pad=.7", facecolor="#F4F7F9", edgecolor="#C9D3D9"))
        fig.suptitle("Real annotated cube scale vs the new 5–20-side simulation", fontsize=17)
        fig.savefig(OUT / "real_vs_synthetic_cube_scale.png", dpi=180)
        fig.savefig(OUT / "real_vs_synthetic_cube_scale.pdf")
        plt.close(fig)

    report = [
        "# 真实魔方在图像中的大小与距离估计",
        "",
        f"数据：3059 张真实图像的 {len(real)} 个人工魔方框；对照新生成的 {len(synth)} 帧。",
        "真实数据能直接量到人工外框尺寸；外框面积包含背景，不等于魔方可见面的像素数。",
        "由于原图分辨率不完全相同，主图把图像短边统一换算到 720 px；原生像素统计也保留在 summary.json。",
        f"真实框短边中位数为 {np.median(real_short):.1f} px（换算后），新模拟框为 {np.median(sim_short):.1f} px。",
        f"真实框面积中位数为 {np.median(real_area):.1f} px²，模拟框为 {np.median(sim_area):.1f} px²；前者约为后者 {np.median(real_area)/np.median(sim_area):.1f} 倍。",
        f"仅 {(real_short <= sim_short.max()).sum()}/{len(real_short)} 个真实框短边落在新模拟集的最大短边（{sim_short.max():.0f} px）以内。",
        "真实标注文件没有逐帧实测焦距、相机标定结果或深度，因此无法知道真实距离。",
        "图 C 的实线/虚线是分别假定等效焦距 390、900、1600 px 和实物边长 57 mm 时，用 `f / 外框短边` 算出的尺度代理。它不是真实距离；视角、转层形状与实际魔方尺寸也会改变换算。",
        "由此可以确定两批图像的魔方像素大小相差显著；不能仅凭这批标注断言真实魔方具体距离。",
        "",
        "数据行见 cube_scale_rows.csv，统计见 summary.json，绘图代码见 tools/pose_speedup_v041/plot_real_scale.py。",
    ]
    (OUT / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUT), "real_short": summary["real_bbox_short_720_px"],
                      "sim_short": summary["synthetic_bbox_short_720_px"],
                      "real_proxy_distance": summary["real_equivalent_distance_sides"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
