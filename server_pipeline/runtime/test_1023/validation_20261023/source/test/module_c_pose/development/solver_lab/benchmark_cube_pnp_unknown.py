"""20 例未知对应 Cube-PnP 基准与四面板可视化。

该基准专门计量假设生成和固定映射精化阶段；全根 Julia oracle 不计入本基准，
以便快速、稳定地比较计算优化。输出写入 ``test/module_c_pose/development/solver_lab/output/``。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import CENTERS_3D, camera_matrix, get_dynamic_corners, model_edges_3d  # noqa: E402
from cube_pnp_symmetry import canonical_mapping_key  # noqa: E402
from cube_pnp_unknown import generate_discrete_correspondence_hypotheses  # noqa: E402
from test_cube_pnp_completeness import build_cases, project_oracle, visible_refs  # noqa: E402
from test_cube_pnp_sparse_observations import shuffled_observations  # noqa: E402
from test_cube_pnp_sparse_random import strongest_visible_base  # noqa: E402

IMG_W, IMG_H = 1920, 1080
PANEL_W, PANEL_H = IMG_W // 2, IMG_H // 2


def _draw_edges(canvas, rvec, tvec, theta1, theta2, K, color, thickness=1):
    edges, normals = model_edges_3d("z", theta1, theta2)
    R, _ = cv2.Rodrigues(rvec)
    visible = np.where((normals @ R.T)[:, 2] < -1e-3)[0]
    if not len(visible):
        return
    projected, _ = cv2.projectPoints(edges[visible].reshape(-1, 3), rvec, tvec, K, None)
    for p1, p2 in projected.reshape(-1, 2, 2):
        cv2.line(canvas, tuple(np.rint(p1).astype(int)), tuple(np.rint(p2).astype(int)),
                 color, thickness, cv2.LINE_AA)


def _draw_points(canvas, points, color, marker):
    for point in points:
        xy = tuple(np.rint(point).astype(int))
        cv2.drawMarker(canvas, xy, color, marker, 16, 2, cv2.LINE_AA)


def _put_lines(canvas, lines, origin=(20, 34), step=27, color=(235, 235, 235), scale=0.58):
    for index, line in enumerate(lines):
        point = (origin[0], origin[1] + index * step)
        cv2.putText(canvas, line, point, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, line, point, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 1, cv2.LINE_AA)


def _render_case(label, extra_count, centers, corners, gt, best, elapsed_s,
                 generated_count, hypothesis_count, recalled, K):
    rvec_gt, tvec_gt, theta1_gt, theta2_gt = gt
    layers = []
    for rvec, tvec, theta1, theta2, edge_color in (
        (rvec_gt, tvec_gt, theta1_gt, theta2_gt, (105, 105, 105)),
        (best.rvec, best.tvec, best.theta1_deg, best.theta2_deg, (225, 225, 225)),
    ):
        panel = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        _draw_edges(panel, rvec, tvec, theta1, theta2, K, edge_color)
        _draw_points(panel, centers, (0, 80, 255), cv2.MARKER_TILTED_CROSS)
        _draw_points(panel, corners, (0, 165, 255), cv2.MARKER_CROSS)
        layers.append(panel)

    overlay = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    _draw_edges(overlay, rvec_gt, tvec_gt, theta1_gt, theta2_gt, K, (100, 100, 100))
    _draw_edges(overlay, best.rvec, best.tvec, best.theta1_deg, best.theta2_deg,
                K, (255, 220, 0))
    dynamic = get_dynamic_corners("z", best.theta1_deg, best.theta2_deg)
    model_sets = (CENTERS_3D[best.validation.center_map], dynamic[best.validation.corner_map])
    for observed, model, color in zip((centers, corners), model_sets,
                                      ((0, 80, 255), (0, 165, 255))):
        projected, _ = cv2.projectPoints(model, best.rvec, best.tvec, K, None)
        for source, target in zip(observed, projected.reshape(-1, 2)):
            cv2.line(overlay, tuple(np.rint(source).astype(int)),
                     tuple(np.rint(target).astype(int)), color, 2, cv2.LINE_AA)
            _draw_points(overlay, np.asarray([source]), color, cv2.MARKER_CROSS)

    resize = lambda image: cv2.resize(image, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    canvas[:PANEL_H, :PANEL_W] = resize(layers[0])
    canvas[:PANEL_H, PANEL_W:] = resize(layers[1])
    canvas[PANEL_H:, :PANEL_W] = resize(overlay)
    hud = canvas[PANEL_H:, PANEL_W:]
    status_color = (0, 220, 0) if recalled else (0, 60, 255)
    _put_lines(hud, [
        f"{label}  sparse=4+{extra_count}",
        f"PASS={recalled}", "",
        "GT params:",
        f"  theta=({theta1_gt:+.3f}, {theta2_gt:+.3f}) deg",
        f"  t=({tvec_gt[0,0]:+.2f}, {tvec_gt[1,0]:+.2f}, {tvec_gt[2,0]:+.2f})",
        "", "Solved orbit representative:",
        f"  theta=({best.theta1_deg:+.3f}, {best.theta2_deg:+.3f}) deg",
        f"  t=({best.tvec[0,0]:+.2f}, {best.tvec[1,0]:+.2f}, {best.tvec[2,0]:+.2f})",
        "", "Residual / workload:",
        f"  RMS={best.validation.rms_px:.3e} px",
        f"  max={best.validation.max_px:.3e} px",
        f"  SQPnP candidates={generated_count}",
        f"  polished mappings={hypothesis_count}",
        f"  elapsed={elapsed_s:.3f} s",
        f"  obs={len(centers)}C+{len(corners)}V",
    ])
    cv2.putText(hud, "PASS" if recalled else "FAIL", (PANEL_W - 185, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 1.7, status_color, 4, cv2.LINE_AA)
    cv2.line(canvas, (PANEL_W, 0), (PANEL_W, IMG_H), (60, 60, 60), 2)
    cv2.line(canvas, (0, PANEL_H), (IMG_W, PANEL_H), (60, 60, 60), 2)
    _put_lines(canvas, ["(1) GT projection + observations"], step=0, scale=0.7)
    _put_lines(canvas, ["(2) Solved projection + observations"],
               origin=(PANEL_W + 20, 34), step=0, scale=0.7)
    _put_lines(canvas, ["(3) GT(gray) vs solved(yellow) + residual"],
               origin=(20, PANEL_H + 34), step=0, scale=0.7)
    return canvas


def _contact_sheet(images):
    thumbs = [cv2.resize(image, (480, 270), interpolation=cv2.INTER_AREA) for image in images]
    sheet = np.zeros((4 * 270, 5 * 480, 3), dtype=np.uint8)
    for index, image in enumerate(thumbs):
        row, col = divmod(index, 5)
        sheet[row * 270:(row + 1) * 270, col * 480:(col + 1) * 480] = image
    return sheet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "output" / "cube_pnp_unknown_baseline20")
    args = parser.parse_args()
    cases = build_cases()
    if args.cases > len(cases):
        raise SystemExit(f"requested {args.cases} cases, only {len(cases)} are defined")
    args.output.mkdir(parents=True, exist_ok=True)
    K = camera_matrix(IMG_W, IMG_H)
    records = []
    images = []

    for index, (label, rvec, tvec, theta1, theta2) in enumerate(cases[:args.cases]):
        visible = visible_refs(rvec)
        base = strongest_visible_base(visible, rvec, tvec, theta1, theta2, K)
        remaining = [ref for ref in visible if ref not in base]
        rng = np.random.default_rng(31000 + index)
        rng.shuffle(remaining)
        extra_count = 1 + index % 3
        refs = base + remaining[:extra_count]
        points = project_oracle(refs, theta1, theta2, rvec, tvec, K)
        centers, corners, center_gt, corner_gt = shuffled_observations(refs, points, rng)

        started = time.perf_counter()
        hypotheses, generated_count = generate_discrete_correspondence_hypotheses(
            centers, corners, K,
            theta_grid_deg=(-40.0, 0.0, 40.0),
            max_raw_mappings=256,
            max_polished_hypotheses=128,
        )
        elapsed = time.perf_counter() - started
        if not hypotheses:
            raise SystemExit(f"{label}: no hypothesis")
        gt_orbit_key = canonical_mapping_key(center_gt, corner_gt)
        gt_equivalent = [
            hypothesis for hypothesis in hypotheses
            if canonical_mapping_key(hypothesis.center_map, hypothesis.corner_map) == gt_orbit_key
            and hypothesis.validation.rms_px < 1e-4
            and hypothesis.validation.max_px < 1e-3
        ]
        # 最小 loss 解不一定属于 GT 轨道，尤其 theta=0 时完整立方体 O 群会产生
        # 比 D4 更大的退化轨道。可视化优先展示被召回的 GT 轨道代表。
        best = min(gt_equivalent, key=lambda item: item.validation.rms_px) \
            if gt_equivalent else hypotheses[0]
        recalled = bool(gt_equivalent)
        record = {
            "index": index,
            "label": label,
            "extra_count": extra_count,
            "center_count": len(centers),
            "corner_count": len(corners),
            "generated_candidates": generated_count,
            "polished_hypotheses": len(hypotheses),
            "elapsed_s": elapsed,
            "best_rms_px": best.validation.rms_px,
            "best_max_px": best.validation.max_px,
            "gt_orbit_recalled": recalled,
        }
        records.append(record)
        print(f"[{index + 1:02d}/{args.cases}] {label:<14} 4+{extra_count} "
              f"raw={generated_count:<6} maps={len(hypotheses):<3} "
              f"rms={best.validation.rms_px:.2e}px time={elapsed:.3f}s "
              f"{'PASS' if recalled else 'FAIL'}", flush=True)
        image = _render_case(label, extra_count, centers, corners,
                             (rvec, tvec, theta1, theta2), best, elapsed,
                             generated_count, len(hypotheses), recalled, K)
        images.append(image)
        cv2.imwrite(str(args.output / f"case_{index:02d}_{label}.png"), image)

    elapsed_values = np.asarray([item["elapsed_s"] for item in records])
    summary = {
        "schema": 1,
        "case_count": len(records),
        "recall_count": sum(item["gt_orbit_recalled"] for item in records),
        "recall_rate": float(np.mean([item["gt_orbit_recalled"] for item in records])),
        "total_elapsed_s": float(elapsed_values.sum()),
        "mean_elapsed_s": float(elapsed_values.mean()),
        "median_elapsed_s": float(np.median(elapsed_values)),
        "p95_elapsed_s": float(np.percentile(elapsed_values, 95)),
        "records": records,
    }
    with (args.output / "benchmark.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    cv2.imwrite(str(args.output / "overview_20.png"), _contact_sheet(images))
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))
    if summary["recall_count"] != len(records):
        raise SystemExit("benchmark GT orbit recall failed")


if __name__ == "__main__":
    main()
