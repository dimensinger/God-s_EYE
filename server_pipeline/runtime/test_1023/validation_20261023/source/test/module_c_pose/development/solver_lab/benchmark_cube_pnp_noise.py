"""未知对应 Cube-PnP 的高斯像素噪声鲁棒性基准。

默认规模为 20 姿态 × 3 个稀疏级别 × 6 个噪声档位，共 360 次求解。
输出 JSON 源数据、PNG/SVG/PDF 汇总图，以及每个噪声档位一个四面板示例。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from benchmark_cube_pnp_unknown import _render_case  # noqa: E402
from cube_pnp_symmetry import CUBE_Z_SYMMETRIES, canonical_mapping_key  # noqa: E402
from cube_pnp_unknown import generate_discrete_correspondence_hypotheses  # noqa: E402
from test_cube_pnp_completeness import build_cases, project_oracle, visible_refs  # noqa: E402
from test_cube_pnp_sparse_observations import shuffled_observations  # noqa: E402
from test_cube_pnp_sparse_random import strongest_visible_base  # noqa: E402

IMG_W, IMG_H = 1920, 1080
ROTATION_LIMIT_DEG = 5.0
TRANSLATION_LIMIT = 0.05
THETA_LIMIT_DEG = 2.0


def _rotation_error_deg(rvec_a: np.ndarray, rvec_b: np.ndarray) -> float:
    Ra, _ = cv2.Rodrigues(rvec_a)
    Rb, _ = cv2.Rodrigues(rvec_b)
    delta = Ra @ Rb.T
    cosine = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def _aligned_errors(hypothesis, center_gt, corner_gt, rvec_gt, tvec_gt,
                    theta1_gt, theta2_gt):
    for symmetry in CUBE_Z_SYMMETRIES:
        center_map, corner_map = symmetry.transform_maps(center_gt, corner_gt)
        if not np.array_equal(center_map, hypothesis.center_map):
            continue
        if not np.array_equal(corner_map, hypothesis.corner_map):
            continue
        rvec_ref, tvec_ref = symmetry.transform_pose(rvec_gt, tvec_gt)
        theta1_ref, theta2_ref = symmetry.transform_thetas(theta1_gt, theta2_gt)
        return (
            _rotation_error_deg(hypothesis.rvec, rvec_ref),
            float(np.linalg.norm(hypothesis.tvec - tvec_ref) /
                  max(np.linalg.norm(tvec_ref), 1e-12)),
            max(abs(hypothesis.theta1_deg - theta1_ref),
                abs(hypothesis.theta2_deg - theta2_ref)),
        )
    return None


def _prepare_observation(case_index: int, extra_count: int, noise_px: float,
                         repeat: int):
    label, rvec, tvec, theta1, theta2 = build_cases()[case_index]
    K = camera_matrix(IMG_W, IMG_H)
    visible = visible_refs(rvec)
    base = strongest_visible_base(visible, rvec, tvec, theta1, theta2, K)
    remaining = [ref for ref in visible if ref not in base]
    selection_rng = np.random.default_rng(41000 + 100 * case_index + extra_count)
    selection_rng.shuffle(remaining)
    refs = base + remaining[:extra_count]
    clean = project_oracle(refs, theta1, theta2, rvec, tvec, K)
    centers, corners, center_gt, corner_gt = shuffled_observations(
        refs, clean, selection_rng
    )
    noise_rng = np.random.default_rng(
        51000 + 100000 * repeat + 1000 * case_index + 10 * extra_count
        + int(round(noise_px * 10))
    )
    centers = centers + noise_rng.normal(0.0, noise_px, centers.shape)
    corners = corners + noise_rng.normal(0.0, noise_px, corners.shape)
    return label, rvec, tvec, theta1, theta2, K, centers, corners, center_gt, corner_gt


def _run_trial(task):
    (case_index, extra_count, noise_px, repeat, render_path,
     max_raw_mappings, max_polished_hypotheses) = task
    (label, rvec, tvec, theta1, theta2, K, centers, corners,
     center_gt, corner_gt) = _prepare_observation(
        case_index, extra_count, noise_px, repeat
    )
    started = time.perf_counter()
    hypotheses, generated_count = generate_discrete_correspondence_hypotheses(
        centers, corners, K,
        theta_grid_deg=(-40.0, 0.0, 40.0),
        max_raw_mappings=max_raw_mappings,
        max_polished_hypotheses=max_polished_hypotheses,
    )
    elapsed = time.perf_counter() - started
    gt_key = canonical_mapping_key(center_gt, corner_gt)
    matching = [
        (rank, hypothesis, _aligned_errors(
            hypothesis, center_gt, corner_gt, rvec, tvec, theta1, theta2
        ))
        for rank, hypothesis in enumerate(hypotheses)
        if canonical_mapping_key(hypothesis.center_map, hypothesis.corner_map) == gt_key
    ]
    matching = [item for item in matching if item[2] is not None]
    if matching:
        gt_rank, gt_hypothesis, errors = matching[0]
        rotation_error, translation_error, theta_error = errors
        oracle_success = (
            rotation_error < ROTATION_LIMIT_DEG
            and translation_error < TRANSLATION_LIMIT
            and theta_error < THETA_LIMIT_DEG
        )
        gt_rms = gt_hypothesis.validation.rms_px
        loss_gap = gt_rms - hypotheses[0].validation.rms_px
    else:
        gt_rank, gt_hypothesis = -1, None
        rotation_error = translation_error = theta_error = math.inf
        oracle_success = False
        gt_rms = loss_gap = math.inf
    top1_errors = (
        _aligned_errors(hypotheses[0], center_gt, corner_gt,
                        rvec, tvec, theta1, theta2)
        if hypotheses else None
    )
    top1_success = bool(
        top1_errors is not None
        and top1_errors[0] < ROTATION_LIMIT_DEG
        and top1_errors[1] < TRANSLATION_LIMIT
        and top1_errors[2] < THETA_LIMIT_DEG
    )
    if not matching:
        failure_mode = "mapping_missing"
    elif not oracle_success:
        failure_mode = "parameter_error"
    elif not top1_success:
        failure_mode = "ranking_error"
    else:
        failure_mode = "success"

    if render_path is not None and hypotheses:
        shown = gt_hypothesis if gt_hypothesis is not None else hypotheses[0]
        image = _render_case(
            f"{label}_noise{noise_px:g}", extra_count, centers, corners,
            (rvec, tvec, theta1, theta2), shown, elapsed,
            generated_count, len(hypotheses), oracle_success, K,
        )
        cv2.imwrite(str(render_path), image)

    return {
        "case_index": case_index,
        "label": label,
        "extra_count": extra_count,
        "noise_px": noise_px,
        "repeat": repeat,
        "center_count": len(centers),
        "corner_count": len(corners),
        "generated_candidates": generated_count,
        "hypothesis_count": len(hypotheses),
        "elapsed_s": elapsed,
        "gt_mapping_present": bool(matching),
        "gt_rank": gt_rank,
        "oracle_success": bool(oracle_success),
        "top1_success": top1_success,
        "rotation_error_deg": rotation_error,
        "translation_error_fraction": translation_error,
        "theta_error_deg": theta_error,
        "gt_reprojection_rms_px": gt_rms,
        "loss_gap_px": loss_gap,
        "failure_mode": failure_mode,
    }


def _rate(records, key):
    return 100.0 * float(np.mean([record[key] for record in records]))


def _finite_median(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else math.nan


def _plot_summary(records, noise_levels, output_dir):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    })
    sparse_levels = (1, 2, 3)
    oracle = np.zeros((3, len(noise_levels)))
    top1 = np.zeros_like(oracle)
    for row, extra in enumerate(sparse_levels):
        for col, noise in enumerate(noise_levels):
            subset = [r for r in records if r["extra_count"] == extra and r["noise_px"] == noise]
            oracle[row, col] = _rate(subset, "oracle_success")
            top1[row, col] = _rate(subset, "top1_success")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    for axis, matrix, title in (
        (axes[0, 0], oracle, "GT-orbit recall after refinement"),
        (axes[0, 1], top1, "Top-1 correct solution"),
    ):
        image = axis.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="auto")
        axis.set_xticks(range(len(noise_levels)), [f"{x:g}" for x in noise_levels])
        axis.set_yticks(range(3), ["4+1", "4+2", "4+3"])
        axis.set_xlabel("Keypoint noise σ (px)")
        axis.set_ylabel("Sparse observations")
        axis.set_title(title, loc="left", fontweight="bold")
        for row in range(3):
            for col in range(len(noise_levels)):
                color = "white" if matrix[row, col] >= 55 else "#202020"
                axis.text(col, row, f"{matrix[row, col]:.0f}", ha="center", va="center", color=color)
    fig.colorbar(image, ax=axes[:1, :], label="Success rate (%)", shrink=0.75)

    colors = {"rotation_error_deg": "#3569A8", "theta_error_deg": "#D0803C"}
    labels = {"rotation_error_deg": "Rotation", "theta_error_deg": "Layer angle"}
    for metric in colors:
        medians = []
        p90 = []
        for noise in noise_levels:
            values = np.asarray([
                r[metric] for r in records
                if r["noise_px"] == noise and np.isfinite(r[metric])
            ])
            medians.append(np.median(values) if len(values) else math.nan)
            p90.append(np.percentile(values, 90) if len(values) else math.nan)
        axes[1, 0].plot(noise_levels, medians, marker="o", color=colors[metric], label=labels[metric])
        axes[1, 0].fill_between(noise_levels, medians, p90, color=colors[metric], alpha=0.16)
    axes[1, 0].axhline(THETA_LIMIT_DEG, color="#777777", linestyle="--", linewidth=0.8,
                       label="2° theta threshold")
    axes[1, 0].set_xlabel("Keypoint noise σ (px)")
    axes[1, 0].set_ylabel("Error (degrees); band: median–P90")
    axes[1, 0].set_title("Parameter stability", loc="left", fontweight="bold")
    axes[1, 0].legend(ncol=2)

    modes = ("success", "ranking_error", "parameter_error", "mapping_missing")
    mode_labels = ("Success", "Ranking", "Parameter", "Mapping missing")
    mode_colors = ("#4D9974", "#E6B566", "#D77A61", "#8A8F98")
    categorical_x = np.arange(len(noise_levels))
    bottom = np.zeros(len(noise_levels))
    for mode, label, color in zip(modes, mode_labels, mode_colors):
        rates = []
        for noise in noise_levels:
            subset = [r for r in records if r["noise_px"] == noise]
            rates.append(100.0 * sum(r["failure_mode"] == mode for r in subset) / len(subset))
        axes[1, 1].bar(categorical_x, rates, bottom=bottom, width=0.72,
                       color=color, label=label)
        bottom += np.asarray(rates)
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].set_xticks(categorical_x, [f"{x:g}" for x in noise_levels])
    axes[1, 1].set_xlabel("Keypoint noise σ (px)")
    axes[1, 1].set_ylabel("Trials (%)")
    axes[1, 1].set_title("Failure attribution", loc="left", fontweight="bold")
    axes[1, 1].legend(ncol=2)
    for label, axis in zip("abcd", axes.flat):
        axis.text(-0.13, 1.08, label, transform=axis.transAxes,
                  fontsize=9, fontweight="bold", va="top")
    fig.suptitle("Unknown-correspondence Cube-PnP robustness", fontsize=10, fontweight="bold")
    for suffix, kwargs in (("png", {"dpi": 300}), ("svg", {}), ("pdf", {})):
        fig.savefig(output_dir / f"noise_robustness.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)
    return oracle, top1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--noise", default="0,0.5,1,2,4,8")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-raw-mappings", type=int, default=64)
    parser.add_argument("--max-polished-hypotheses", type=int, default=64)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "output" / "cube_pnp_noise")
    args = parser.parse_args()
    noise_levels = tuple(float(value) for value in args.noise.split(","))
    if args.cases > len(build_cases()):
        raise SystemExit("requested more cases than build_cases provides")
    args.output.mkdir(parents=True, exist_ok=True)
    representative_dir = args.output / "representatives"
    representative_dir.mkdir(exist_ok=True)
    tasks = []
    for case_index in range(args.cases):
        for extra_count in (1, 2, 3):
            for noise in noise_levels:
                for repeat in range(args.repeats):
                    render_path = None
                    if case_index == 0 and extra_count == 1 and repeat == 0:
                        render_path = representative_dir / f"noise_{noise:g}px.png"
                    tasks.append((
                        case_index, extra_count, noise, repeat, render_path,
                        args.max_raw_mappings, args.max_polished_hypotheses,
                    ))

    started = time.perf_counter()
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(_run_trial, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            records.append(record)
            print(
                f"[{completed:03d}/{len(tasks)}] noise={record['noise_px']:>4g}px "
                f"4+{record['extra_count']} case={record['case_index']:02d} "
                f"rank={record['gt_rank']:>3} {record['failure_mode']}",
                flush=True,
            )
    records.sort(key=lambda r: (r["noise_px"], r["extra_count"], r["case_index"], r["repeat"]))
    wall_time = time.perf_counter() - started
    oracle, top1 = _plot_summary(records, noise_levels, args.output)
    summary = {
        "schema": 1,
        "case_count": args.cases,
        "repeats": args.repeats,
        "trial_count": len(records),
        "noise_levels_px": noise_levels,
        "workers": args.workers,
        "max_raw_mappings": args.max_raw_mappings,
        "max_polished_hypotheses": args.max_polished_hypotheses,
        "wall_time_s": wall_time,
        "thresholds": {
            "rotation_error_deg": ROTATION_LIMIT_DEG,
            "translation_error_fraction": TRANSLATION_LIMIT,
            "theta_error_deg": THETA_LIMIT_DEG,
        },
        "oracle_success_percent": oracle.tolist(),
        "top1_success_percent": top1.tolist(),
        "records": records,
    }
    with (args.output / "noise_benchmark.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=True)
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
