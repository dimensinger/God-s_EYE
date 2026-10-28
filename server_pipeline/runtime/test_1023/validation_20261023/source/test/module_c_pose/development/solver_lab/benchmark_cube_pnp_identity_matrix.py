"""穷尽68种跨层无序四角集合×4种离轴中心身份，并输出逐组合诊断图。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix, model_edges_3d  # noqa: E402
from cube_2x2_all_roots import QuotientPoseSolution, solve_all_quotient_roots_batch  # noqa: E402
from cube_2x2_polynomial import (  # noqa: E402
    build_corner_quotient_system,
    quotient_pose,
    split_layer_angles_from_center,
)
from cube_pnp_identity_fixtures import (  # noqa: E402
    IDENTITY_PROTOCOL,
    IDENTITY_SEED,
    generate_identity_fixtures,
)
from cube_pnp_prototype import model_points  # noqa: E402


PROJECTION_W, IMAGE_H = 800, 720
IMAGE_W = 1280


def _rz(angle_deg: float) -> np.ndarray:
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rotation_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    ra, _ = cv2.Rodrigues(np.asarray(a).reshape(3, 1))
    rb, _ = cv2.Rodrigues(np.asarray(b).reshape(3, 1))
    cosine = np.clip((np.trace(ra @ rb.T) - 1.0) / 2.0, -1.0, 1.0)
    return math.degrees(math.acos(float(cosine)))


def _angle_error_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _put_lines(canvas: np.ndarray, lines: list[str], origin=(825, 40)) -> None:
    for index, line in enumerate(lines):
        point = (origin[0], origin[1] + 28 * index)
        cv2.putText(canvas, line, point, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, line, point, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (225, 225, 225), 1, cv2.LINE_AA)


def _draw_edges(canvas, rvec, tvec, theta1, theta2, K, color, thickness):
    edges, normals = model_edges_3d("z", theta1, theta2)
    rotation, _ = cv2.Rodrigues(rvec)
    visible = np.where((normals @ rotation.T)[:, 2] < -1e-3)[0]
    projected, _ = cv2.projectPoints(
        edges[visible].reshape(-1, 3), rvec, tvec, K, None
    )
    for p1, p2 in projected.reshape(-1, 2, 2):
        cv2.line(canvas, tuple(np.rint(p1).astype(int)),
                 tuple(np.rint(p2).astype(int)), color, thickness, cv2.LINE_AA)


def _render_case(path: Path, fixture, observed, K, report, solved, record, total) -> None:
    canvas = np.full((IMAGE_H, IMAGE_W, 3), 15, dtype=np.uint8)
    canvas[:, PROJECTION_W:] = (25, 25, 25)
    _draw_edges(canvas, fixture.rvec, fixture.tvec, fixture.theta1_deg,
                fixture.theta2_deg, K, (100, 100, 100), 1)
    if solved is not None:
        rvec, tvec, theta1, theta2 = solved
        _draw_edges(canvas, rvec, tvec, theta1, theta2, K, (255, 220, 0), 2)
        refs = (fixture.center_ref,) + fixture.corner_refs
        projected, _ = cv2.projectPoints(
            model_points(refs, theta1, theta2), rvec, tvec, K, None
        )
        for source, target in zip(observed, projected.reshape(-1, 2)):
            cv2.line(canvas, tuple(np.rint(source).astype(int)),
                     tuple(np.rint(target).astype(int)), (0, 210, 255), 1, cv2.LINE_AA)
    labels = [f"C{fixture.center_ref.index}"] + [
        f"V{ref.index}" for ref in fixture.corner_refs
    ]
    for index, (point, label) in enumerate(zip(observed, labels)):
        xy = tuple(np.rint(point).astype(int))
        color = (80, 80, 255) if index == 0 else (0, 165, 255)
        marker = cv2.MARKER_TILTED_CROSS if index == 0 else cv2.MARKER_CROSS
        cv2.drawMarker(canvas, xy, color, marker, 18, 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (xy[0] + 10, xy[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, (xy[0] + 10, xy[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    status_color = (0, 220, 0) if record["full_recalled"] else (0, 60, 255)
    cv2.putText(canvas, "PASS" if record["full_recalled"] else "FAIL",
                (1050, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.35,
                status_color, 3, cv2.LINE_AA)
    _put_lines(canvas, [
        f"combo {record['combination_index']:03d}/{total - 1:03d}",
        fixture.label,
        f"distribution={fixture.category} center=C{fixture.center_ref.index}",
        "",
        f"GT theta=({fixture.theta1_deg:+.3f},{fixture.theta2_deg:+.3f}) deg",
        f"phi={fixture.theta1_deg + fixture.theta2_deg:+.3f} deg",
        f"quotient/full recall={record['quotient_recalled']}/{record['full_recalled']}",
        "",
        f"paths={record['paths_tracked']} failed={record['paths_failed']}",
        f"infinity={record['paths_at_infinity']}",
        f"finite/distinct={record['reported_roots']}/{record['finite_roots']}",
        f"singular/nonsingular={record['singular_roots']}/{record['nonsingular_roots']}",
        f"real/positive/physical={record['real_roots']}/{record['positive_roots']}/{record['physical_solutions']}",
        "",
        f"build={record['build_ms']:.3f} ms",
        f"homotopy={record['homotopy_ms']:.3f} ms",
        f"root filter={record['postprocess_ms']:.3f} ms",
        f"center split={record['split_ms']:.3f} ms",
        f"pose total={record['pose_total_ms']:.3f} ms",
        "",
        "GT: gray   solved: cyan",
        "corners: orange   center: red",
    ])
    cv2.line(canvas, (PROJECTION_W, 0), (PROJECTION_W, IMAGE_H),
             (70, 70, 70), 2)
    cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_PNG_COMPRESSION), 5])


def _write_overviews(image_paths: list[Path], output: Path) -> None:
    for page_start in range(0, len(image_paths), 16):
        page = np.full((720, 1280, 3), 12, dtype=np.uint8)
        for slot, path in enumerate(image_paths[page_start:page_start + 16]):
            image = cv2.imread(str(path))
            thumb = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
            row, col = divmod(slot, 4)
            page[row * 180:(row + 1) * 180, col * 320:(col + 1) * 320] = thumb
        cv2.imwrite(str(output / f"overview_{page_start // 16:02d}.png"), page)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--julia-bin", type=Path, required=True)
    parser.add_argument("--julia-project", type=Path, required=True)
    parser.add_argument("--julia-depot", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "output" / "cube_pnp_identity_matrix",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = generate_identity_fixtures()
    if args.limit is not None:
        fixtures = fixtures[:args.limit]
    K = camera_matrix(PROJECTION_W, IMAGE_H)
    systems, corner_pixels, all_pixels, build_ms = [], [], [], []
    for fixture in fixtures:
        refs = (fixture.center_ref,) + fixture.corner_refs
        observed, _ = cv2.projectPoints(
            model_points(refs, fixture.theta1_deg, fixture.theta2_deg),
            fixture.rvec, fixture.tvec, K, None,
        )
        observed = observed.reshape(-1, 2)
        started = time.perf_counter()
        system = build_corner_quotient_system(observed[1:], fixture.corner_refs, K)
        build_ms.append((time.perf_counter() - started) * 1000.0)
        systems.append(system)
        corner_pixels.append(observed[1:])
        all_pixels.append(observed)

    wall_start = time.perf_counter()
    reports = solve_all_quotient_roots_batch(
        systems, corner_pixels, [fixture.corner_refs for fixture in fixtures], K,
        julia_bin=args.julia_bin,
        julia_project=args.julia_project,
        julia_depot=args.julia_depot,
    )
    batch_wall = time.perf_counter() - wall_start
    records, image_paths = [], []
    for index, (fixture, report, observed) in enumerate(zip(fixtures, reports, all_pixels)):
        quotient_gt = quotient_pose(fixture.rvec, fixture.theta1_deg)
        phi_gt = fixture.theta1_deg + fixture.theta2_deg
        quotient_matches: list[QuotientPoseSolution] = []
        solved_matches = []
        split_started = time.perf_counter()
        for solution in report.physical_solutions:
            q_error = max(
                _rotation_error_deg(solution.quotient_rvec, quotient_gt),
                float(np.linalg.norm(solution.tvec - fixture.tvec)),
                _angle_error_deg(solution.phi_deg, phi_gt),
            )
            if q_error <= 1e-4:
                quotient_matches.append(solution)
            split = split_layer_angles_from_center(
                observed[0], fixture.center_ref.index, K,
                solution.quotient_rvec, solution.tvec, solution.phi_deg,
            )
            if split.circle_residual > 1e-6:
                continue
            quotient_rotation, _ = cv2.Rodrigues(solution.quotient_rvec)
            recovered_rvec, _ = cv2.Rodrigues(
                quotient_rotation @ _rz(split.theta1_deg)
            )
            error = max(
                _rotation_error_deg(recovered_rvec, fixture.rvec),
                float(np.linalg.norm(solution.tvec - fixture.tvec)),
                _angle_error_deg(split.theta1_deg, fixture.theta1_deg),
                _angle_error_deg(split.theta2_deg, fixture.theta2_deg),
            )
            if error <= 1e-4:
                solved_matches.append((
                    recovered_rvec, solution.tvec,
                    split.theta1_deg, split.theta2_deg,
                ))
        split_ms = (time.perf_counter() - split_started) * 1000.0
        stats = report.stats
        record = {
            "combination_index": index,
            "label": fixture.label,
            "distribution": fixture.category,
            "corner_indices": [ref.index for ref in fixture.corner_refs],
            "center_index": fixture.center_ref.index,
            "theta1_deg": fixture.theta1_deg,
            "theta2_deg": fixture.theta2_deg,
            "paths_tracked": stats.paths_tracked,
            "paths_failed": stats.paths_failed,
            "paths_at_infinity": stats.paths_at_infinity,
            "singular_roots": stats.singular_roots,
            "nonsingular_roots": stats.nonsingular_roots,
            "reported_roots": stats.reported_roots,
            "finite_roots": len(report.complex_roots),
            "real_roots": len(report.real_roots),
            "positive_roots": len(report.positive_depth_roots),
            "physical_solutions": len(report.physical_solutions),
            "quotient_recalled": bool(quotient_matches),
            "full_recalled": bool(solved_matches),
            "build_ms": build_ms[index],
            "homotopy_ms": stats.elapsed_seconds * 1000.0,
            "postprocess_ms": report.postprocess_seconds * 1000.0,
            "split_ms": split_ms,
        }
        record["pose_total_ms"] = sum(record[key] for key in (
            "build_ms", "homotopy_ms", "postprocess_ms", "split_ms"
        ))
        records.append(record)
        image_path = args.output / f"combo_{index:03d}_{fixture.label}.png"
        _render_case(
            image_path, fixture, observed, K, report,
            solved_matches[0] if solved_matches else None, record, len(fixtures),
        )
        image_paths.append(image_path)
        print(
            f"[{index + 1:03d}/{len(fixtures):03d}] {fixture.label:<24s} "
            f"roots={record['finite_roots']:2d}/{record['real_roots']}/"
            f"{record['physical_solutions']} time={record['pose_total_ms']:.2f}ms "
            f"{'PASS' if record['full_recalled'] else 'FAIL'}",
            flush=True,
        )

    _write_overviews(image_paths, args.output)
    fieldnames = list(records[0])
    with (args.output / "identity_matrix.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    times = np.asarray([record["pose_total_ms"] for record in records])
    finite_counts = sorted({record["finite_roots"] for record in records})
    summary = {
        "protocol": IDENTITY_PROTOCOL,
        "seed": IDENTITY_SEED,
        "combination_count": len(records),
        "recall_count": sum(record["full_recalled"] for record in records),
        "failed_path_combinations": sum(record["paths_failed"] > 0 for record in records),
        "finite_root_counts": finite_counts,
        "batch_wall_seconds": batch_wall,
        "pose_time_p50_ms": float(np.median(times)),
        "pose_time_p95_ms": float(np.percentile(times, 95)),
        "pose_time_max_ms": float(np.max(times)),
        "diagnostic_image_count": len(image_paths),
        "overview_page_count": math.ceil(len(image_paths) / 16),
    }
    (args.output / "benchmark.json").write_text(
        json.dumps({"summary": summary, "records": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    if summary["recall_count"] != len(records):
        raise SystemExit("identity matrix recall gate failed")
    if summary["failed_path_combinations"]:
        raise SystemExit("identity matrix has failed homotopy paths")


if __name__ == "__main__":
    main()
