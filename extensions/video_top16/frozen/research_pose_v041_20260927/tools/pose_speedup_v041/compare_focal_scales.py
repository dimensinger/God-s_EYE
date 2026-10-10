"""Compare real annotated bbox scale with the paired 390/2400px scenes."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


WORK = Path(__file__).resolve().parents[2]
REAL = Path("D:/Projects/other/GodsEye/artifacts/yolom_reverse_ablation_20260920/real3059_keypoint_spatial_20260921/per_cube.jsonl")
LOW = WORK / "inputs/standard500_d5_20_57mm/hidden_gt.jsonl"
HIGH = WORK / "inputs/size_matched500_d5_20_57mm_f2400/hidden_gt.jsonl"
OUT = WORK / "artifacts/pose_speedup_v041/20260927_focal_size_comparison"


def load(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(x) for x in handle if x.strip()]


def cdf(values):
    values = np.sort(values)
    return values, np.arange(1, len(values) + 1) / len(values)


def main():
    real, low, high = load(REAL), load(LOW), load(HIGH)
    assert len(real) == 3194 and len(low) == len(high) == 500
    rshort = np.asarray([
        min(row["gt_bbox_xyxy"][2] - row["gt_bbox_xyxy"][0],
            row["gt_bbox_xyxy"][3] - row["gt_bbox_xyxy"][1])
        * 720 / min(row["image_size"]) for row in real
    ])
    rarea = np.asarray([
        (row["gt_bbox_xyxy"][2] - row["gt_bbox_xyxy"][0])
        * (row["gt_bbox_xyxy"][3] - row["gt_bbox_xyxy"][1])
        * (720 / min(row["image_size"])) ** 2 for row in real
    ])
    short = lambda rows: np.asarray([min(row["scene"]["cube_bbox"][2:]) for row in rows])
    area = lambda rows: np.asarray([np.prod(row["scene"]["cube_bbox"][2:]) for row in rows])
    lo_s, hi_s, lo_a, hi_a = short(low), short(high), area(low), area(high)
    assert all(np.allclose(a["scene"]["rvec_gt"], b["scene"]["rvec_gt"]) for a, b in zip(low, high))
    assert all(np.isclose(np.linalg.norm(a["scene"]["tvec_gt"]), np.linalg.norm(b["scene"]["tvec_gt"])) for a, b in zip(low, high))

    OUT.mkdir(parents=True, exist_ok=True)
    result = {
        "real_instances": len(real), "synthetic_frames": len(low),
        "real_short_px_p05_p50_p95": np.percentile(rshort, [5, 50, 95]).tolist(),
        "f390_short_px_p05_p50_p95": np.percentile(lo_s, [5, 50, 95]).tolist(),
        "f2400_short_px_p05_p50_p95": np.percentile(hi_s, [5, 50, 95]).tolist(),
        "real_bbox_area_px2_median": float(np.median(rarea)),
        "f390_bbox_area_px2_median": float(np.median(lo_a)),
        "f2400_bbox_area_px2_median": float(np.median(hi_a)),
        "f2400_partly_outside_image": sum(
            (lambda s: s["cube_bbox"][0] < 0 or s["cube_bbox"][1] < 0 or
             s["cube_bbox"][0] + s["cube_bbox"][2] > s["width"] or
             s["cube_bbox"][1] + s["cube_bbox"][3] > s["height"])(row["scene"])
            for row in high
        ),
        "focal_2400_status": "hypothetical, chosen to align median bbox width, not calibrated from the real images",
        "size_definition": "annotated rectangle including background, image shorter side normalized to 720px",
    }
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    colors = ("#0072B2", "#D55E00", "#009E73")
    with plt.rc_context({"font.size": 10, "axes.titlesize": 12,
                         "figure.facecolor": "white", "savefig.facecolor": "white"}):
        fig, ax = plt.subplots(2, 2, figsize=(13.4, 9.3), layout="constrained")
        for values, label, color in (
            (rshort, "Real GT, 3,194 boxes", colors[0]),
            (lo_s, "Synthetic f=390px", colors[1]),
            (hi_s, "Synthetic f=2,400px", colors[2]),
        ):
            x, y = cdf(values)
            ax[0, 0].step(x, y, where="post", label=label, color=color, linewidth=2)
        ax[0, 0].set(xlabel="BBox shorter side (px; image short side=720px)",
                     ylabel="Cumulative share", title="A  |  Cube width")
        ax[0, 0].set(xlim=(0, 800), ylim=(0, 1.02))
        ax[0, 0].legend(loc="lower right", fontsize=9)

        edges = np.geomspace(256, 1_048_576, 19)
        for values, label, color in (
            (rarea, "Real GT", colors[0]),
            (lo_a, "Synthetic f=390px", colors[1]),
            (hi_a, "Synthetic f=2,400px", colors[2]),
        ):
            hist, _ = np.histogram(values, bins=edges)
            ax[0, 1].stairs(hist / len(values) * 100, edges=edges,
                            label=label, color=color, linewidth=1.9)
        ax[0, 1].set_xscale("log", base=2)
        ax[0, 1].set(xlabel="BBox area (px²; shared log₂ bins)",
                     ylabel="Share in bin (%)", title="B  |  Pixel area in the box")
        ax[0, 1].legend(loc="upper left", fontsize=9)

        distance = np.asarray([np.linalg.norm(row["scene"]["tvec_gt"]) / 3 for row in high])
        ax[1, 0].scatter(distance, lo_s, s=12, alpha=.35, color=colors[1], label="f=390px")
        ax[1, 0].scatter(distance, hi_s, s=12, alpha=.35, color=colors[2], label="f=2,400px")
        ax[1, 0].axhspan(np.percentile(rshort, 5), np.percentile(rshort, 95),
                         color=colors[0], alpha=.10, label="Real GT 5–95% width")
        ax[1, 0].axhline(np.median(rshort), color=colors[0], linestyle="--", linewidth=1.3)
        ax[1, 0].set(xlabel="Synthetic camera distance / 57mm side",
                     ylabel="Synthetic bbox shorter side (px)",
                     title="C  |  Same poses and distances, changed focal length")
        ax[1, 0].legend(loc="upper right", fontsize=9)

        ax[1, 1].axis("off")
        ax[1, 1].text(.02, .98,
            "Median bbox shorter side\n"
            f"  Real: {np.median(rshort):.0f}px\n"
            f"  f=390px: {np.median(lo_s):.0f}px\n"
            f"  f=2,400px: {np.median(hi_s):.0f}px\n\n"
            "Real frames do not have measured distance.\n"
            "The 2,400px focal length is fitted to bbox size.\n"
            "It is not a measured camera parameter.\n"
            "37/500 matched-scale boxes extend outside the image.\n"
            "BBox area includes background, not only cube pixels.",
            va="top", ha="left", fontsize=11, linespacing=1.6,
            bbox=dict(boxstyle="round,pad=.7", facecolor="#F4F7F9", edgecolor="#C9D3D9"))
        for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
            a.grid(alpha=.22)
        fig.suptitle("What changes when synthetic camera scale matches real bounding boxes?", fontsize=15)
        fig.savefig(OUT / "real_vs_f390_vs_f2400.png", dpi=180)
        fig.savefig(OUT / "real_vs_f390_vs_f2400.pdf")
        plt.close(fig)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
