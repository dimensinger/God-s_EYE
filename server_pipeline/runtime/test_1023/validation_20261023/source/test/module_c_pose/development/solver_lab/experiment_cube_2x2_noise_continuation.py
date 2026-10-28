"""固定噪声方向，追踪四角商系统中无噪声真值根的连续移动。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix, get_dynamic_corners  # noqa: E402
from cube_2x2_polynomial import (  # noqa: E402
    ground_truth_variables, quotient_corner_points, quotient_pose,
)
from cube_2x2_projective_template import (  # noqa: E402
    ProjectiveTemplateBank, solve_projective_template_full,
)
from cube_2x2_unknown_correspondence import (  # noqa: E402
    assignment_orbits, build_assignment_system, d4_assignment_key,
    redundant_equation_roots, refs_for_assignment,
)
from cube_pnp_polynomial import image_bearings  # noqa: E402
from cube_pnp_prototype import (  # noqa: E402
    _recover_pose, _reprojection_rms, model_points,
)


DEFAULT_LEVELS = (0., 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4,
                  1e-3, 2e-3, 4e-3, 6e-3, 8e-3, 1e-2, 1.5e-2, 2e-2)


class BranchTrackingFailure(RuntimeError):
    def __init__(self, rho: float):
        super().__init__(f"real branch could not be continued near rho={rho:g}")
        self.rho = rho


def make_case():
    """沿用已验收 Notebook 的四角跨层场景。"""
    K = camera_matrix(800, 720)
    assignment = (0, 2, 5, 7)
    theta1, theta2 = 23., -14.
    rvec = np.array([[.42], [-.31], [.18]])
    tvec = np.array([[.35], [-.22], [13.5]])
    refs = refs_for_assignment(assignment)
    corners = cv2.projectPoints(model_points(refs, theta1, theta2),
                                rvec, tvec, K, None)[0].reshape(4, 2)
    all_corners = get_dynamic_corners("z", theta1, theta2)
    full_projection = cv2.projectPoints(all_corners, rvec, tvec, K, None)[0].reshape(-1, 2)
    extent = np.ptp(full_projection, axis=0)
    scale_px = float(np.linalg.norm(extent))
    representative = d4_assignment_key(assignment)
    true_root = ground_truth_variables(
        corners, refs, K, quotient_pose(rvec, theta1), tvec, theta1 + theta2)
    return K, corners, representative, true_root, scale_px


def fixed_direction(seed: int) -> np.ndarray:
    """坐标维度 RMS=1；rho*scale_px 精确等于该样本的坐标 RMS。"""
    direction = np.random.default_rng(seed).normal(size=(4, 2))
    return direction / np.sqrt(np.mean(direction * direction))


def square_rows(omitted: int) -> np.ndarray:
    return np.array([index for index in range(7) if index != omitted], dtype=int)


def coefficient_derivative(points: np.ndarray, pixel_direction: np.ndarray,
                           K: np.ndarray, z: np.ndarray) -> np.ndarray:
    """dF/d(rho)：像素沿固定方向扰动时，六条距离式的精确一阶导数。"""
    homogeneous = np.column_stack([points, np.ones(4)])
    raw = (np.linalg.inv(K) @ homogeneous.T).T
    norm = np.linalg.norm(raw, axis=1)
    bearings = raw / norm[:, None]
    raw_dot = (np.linalg.inv(K) @
               np.column_stack([pixel_direction, np.zeros(4)]).T).T
    bearing_dot = (raw_dot - bearings * np.sum(bearings * raw_dot, axis=1)[:, None]) / norm[:, None]
    derivative = np.zeros(7, dtype=complex)
    pair_order = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    for index, (i, j) in enumerate(pair_order):
        dot = bearing_dot[i] @ bearings[j] + bearings[i] @ bearing_dot[j]
        derivative[index] = -2 * z[i] * z[j] * dot
    return derivative


def newton_correct(system, rows: np.ndarray, start: np.ndarray,
                   tolerance: float = 1e-9, max_iterations: int = 25):
    z = np.asarray(start, dtype=complex).copy()
    for iteration in range(max_iterations):
        residual = system.evaluate(z)[rows]
        if np.max(np.abs(residual)) < tolerance:
            return z, iteration, float(np.max(np.abs(residual)))
        jacobian = system.jacobian(z)[rows]
        step = np.linalg.solve(jacobian, -residual)
        z += step
        if not np.all(np.isfinite(z)):
            break
    raise RuntimeError("square-system Newton correction did not converge")


def advance(root: np.ndarray, rho0: float, rho1: float, points0: np.ndarray,
            direction_px: np.ndarray, K: np.ndarray, assignment: tuple[int, ...],
            omitted: int, *, min_step: float = 1e-9):
    """切线预测 + Newton 校正；失败时二分噪声步长。"""
    rows = square_rows(omitted)
    points = points0 + rho0 * direction_px
    old_system = build_assignment_system(points, assignment, K)
    jacobian = old_system.jacobian(root)[rows]
    rhs = coefficient_derivative(points, direction_px, K, root)[rows]
    tangent = np.linalg.solve(jacobian, -rhs)
    predicted = root + (rho1 - rho0) * tangent
    next_system = build_assignment_system(points0 + rho1 * direction_px, assignment, K)
    try:
        corrected, iterations, residual = newton_correct(next_system, rows, predicted)
        correction = np.linalg.norm(corrected - predicted)
        predicted_motion = np.linalg.norm(predicted - root)
        if correction > max(.01, .5 * predicted_motion):
            raise RuntimeError("Newton landed too far from branch predictor")
        return corrected, tangent, iterations, residual, 0
    except (np.linalg.LinAlgError, RuntimeError):
        midpoint = (rho0 + rho1) / 2
        if rho1 - rho0 <= min_step:
            raise BranchTrackingFailure(rho1) from None
        middle, _, iterations1, _, cuts1 = advance(
            root, rho0, midpoint, points0, direction_px, K, assignment, omitted,
            min_step=min_step)
        result, _, iterations2, residual, cuts2 = advance(
            middle, midpoint, rho1, points0, direction_px, K, assignment, omitted,
            min_step=min_step)
        return result, tangent, iterations1 + iterations2, residual, 1 + cuts1 + cuts2


def summarize_pose(root: np.ndarray, points: np.ndarray, assignment: tuple[int, ...],
                   K: np.ndarray) -> tuple[float, float, float]:
    if np.max(np.abs(root.imag)) > 1e-7 or np.any(root.real[:4] <= 0):
        return math.nan, math.nan, math.nan
    real = root.real
    phi = math.degrees(math.atan2(real[5], real[4]))
    refs = refs_for_assignment(assignment)
    object_points = quotient_corner_points(refs, phi)
    camera_points = real[:4, None] * image_bearings(points, K)
    rvec, tvec, alignment = _recover_pose(object_points, camera_points)
    reprojection = _reprojection_rms(object_points, points, rvec, tvec, K)
    return phi, float(alignment), float(reprojection)


def probe_root_pair(rho: float, reference: np.ndarray, points0: np.ndarray,
                    direction_px: np.ndarray, assignment: tuple[int, ...],
                    K: np.ndarray, omitted: int, bank: ProjectiveTemplateBank):
    """在疑似终止点两侧重求全部根，诊断是否实根成对进入复域。"""
    system = build_assignment_system(points0 + rho * direction_px, assignment, K)
    solved, diagnostics = solve_projective_template_full(system, bank=bank, native=False)
    if diagnostics.omitted_equation != omitted:
        return {"rho": rho, "comparable": False,
                "snapshot_omitted_pair_index": diagnostics.omitted_equation}
    closest = sorted(solved.roots, key=lambda root: np.linalg.norm(root - reference))[:2]
    rows = square_rows(omitted)
    return {
        "rho": rho, "comparable": True,
        "roots": [{
            "distance_from_last_completed_root": float(np.linalg.norm(root - reference)),
            "max_imag": float(np.max(np.abs(root.imag))),
            "jacobian_sigma_min": float(np.linalg.svd(
                system.jacobian(root)[rows], compute_uv=False)[-1]),
        } for root in closest],
    }


def run(seed: int, levels: tuple[float, ...], output: Path, audit_roots: bool):
    K, points0, assignment, true_root, scale_px = make_case()
    noise_unit = fixed_direction(seed)
    direction_px = scale_px * noise_unit
    bank = ProjectiveTemplateBank()
    orbit_index = next(index for index, orbit in enumerate(assignment_orbits())
                       if assignment in orbit.members)
    base_system = build_assignment_system(points0, assignment, K)
    solved, diagnostics = solve_projective_template_full(base_system, bank=bank, native=False)
    feasible = redundant_equation_roots(base_system, solved.roots)
    if len(feasible) != 1:
        raise RuntimeError(f"expected one full-seven root for GT orbit, got {len(feasible)}")
    root = feasible[0].astype(complex)
    if np.linalg.norm(root - true_root) > 1e-6:
        raise RuntimeError("selected zero-noise root differs from GT")
    omitted = int(diagnostics.omitted_equation)
    rows = square_rows(omitted)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    rho0 = 0.
    termination = None
    image_diagonal_px = math.hypot(800, 720)
    for rho in levels:
        tangent = np.zeros(6, complex)
        iterations = 0
        cuts = 0
        if rho > rho0:
            try:
                root, tangent, iterations, _, cuts = advance(
                    root, rho0, rho, points0, direction_px, K, assignment, omitted)
            except BranchTrackingFailure as exc:
                termination = {"requested_rho": rho, "last_completed_rho": rho0,
                               "failure_rho_approx": exc.rho,
                               "failure_sigma_px_approx": exc.rho * scale_px,
                               "reason": str(exc)}
                if audit_roots:
                    probe_delta = max(1e-5, exc.rho * 1e-3)
                    termination["root_pair_probe"] = [
                        probe_root_pair(probe_rho, root, points0, direction_px,
                                        assignment, K, omitted, bank)
                        for probe_rho in (exc.rho - probe_delta, exc.rho + probe_delta)
                    ]
                break
        points = points0 + rho * direction_px
        system = build_assignment_system(points, assignment, K)
        equations = system.evaluate(root)
        jacobian = system.jacobian(root)[rows]
        singular = np.linalg.svd(jacobian, compute_uv=False)
        phi, alignment, reprojection = summarize_pose(root, points, assignment, K)
        record = {
            "seed": seed, "orbit_index": orbit_index, "omitted_pair_index": omitted,
            "rho_cube": rho, "rho_image": rho * scale_px / image_diagonal_px,
            "sigma_px": rho * scale_px,
            "displacement_rms_px": float(np.sqrt(np.mean((points - points0) ** 2))),
            "root_drift": float(np.linalg.norm(root - true_root)),
            "max_imag": float(np.max(np.abs(root.imag))),
            "depths": [float(value) for value in root.real[:4]],
            "phi_deg": phi, "phi_error_deg": phi - 9. if np.isfinite(phi) else math.nan,
            "c": float(root[4].real), "s": float(root[5].real),
            "square_residual": float(np.max(np.abs(equations[rows]))),
            "omitted_residual": float(abs(equations[omitted])),
            "jacobian_sigma_min": float(singular[-1]),
            "jacobian_condition": float(singular[0] / singular[-1]),
            "tangent_norm": float(np.linalg.norm(tangent)),
            "newton_iterations": iterations, "step_bisections": cuts,
            "alignment_rms": alignment, "reprojection_rms_px": reprojection,
        }
        if audit_roots:
            try:
                snapshot, snapshot_diagnostics = solve_projective_template_full(
                    system, bank=bank, native=False)
                record["snapshot_omitted_pair_index"] = snapshot_diagnostics.omitted_equation
                if snapshot_diagnostics.omitted_equation == omitted:
                    distances = np.linalg.norm(snapshot.roots - root[None, :], axis=1)
                    record["snapshot_nearest_root_distance"] = float(np.min(distances))
                else:
                    record["snapshot_nearest_root_distance"] = math.nan
                record["snapshot_root_count"] = len(snapshot.roots)
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                record["snapshot_nearest_root_distance"] = math.nan
                record["snapshot_root_count"] = 0
                record["snapshot_error"] = str(exc)
        records.append(record)
        rho0 = rho

    metadata = {
        "definition": "rho_cube = per-coordinate RMS pixel displacement / fixed noiseless full-cube projected bbox diagonal",
        "noise_model": "one fixed Gaussian direction normalized to coordinate RMS=1; y(rho)=y(0)+rho*L*z",
        "scope": "one known true D4 orbit and one selected square-system root; GT used only at rho=0 for branch identification and later diagnostics",
        "seed": seed, "scale_px": scale_px, "K": K.tolist(),
        "image_diagonal_px": image_diagonal_px,
        "pixels_0": points0.tolist(), "noise_direction": noise_unit.tolist(),
        "representative_assignment": assignment, "orbit_index": orbit_index,
        "omitted_pair_index": omitted, "true_root": true_root.tolist(),
        "levels": levels, "termination": termination,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (output / "branch.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [key for key in records[0] if key != "depths"]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    (output / "branch.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    plot(records, output / "branch.png", termination)
    return metadata, records


def plot(records: list[dict], target: Path, termination: dict | None):
    x = np.asarray([record["sigma_px"] for record in records])
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    axes[0, 0].plot(x, [record["phi_error_deg"] for record in records], "o-")
    axes[0, 0].set(ylabel="phi error (deg)", title="Tracked angle branch")
    axes[0, 1].plot(x, [record["root_drift"] for record in records], "o-")
    axes[0, 1].set(ylabel="6D root distance", title="Distance from noiseless root")
    axes[1, 0].plot(x, [record["omitted_residual"] for record in records], "o-", label="7th equation")
    axes[1, 0].plot(x, [record["square_residual"] for record in records], ".-", label="six solved equations")
    axes[1, 0].set(ylabel="distance-equation residual", title="Redundant constraint")
    axes[1, 0].legend()
    axes[1, 1].plot(x, [record["reprojection_rms_px"] for record in records], "o-")
    axes[1, 1].set(ylabel="four-corner RMS (px)", title="Proper-pose reprojection")
    for axis in axes.ravel():
        axis.set_xlabel("coordinate RMS noise (px)")
        axis.grid(alpha=.25)
        if termination:
            stop_px = termination["failure_sigma_px_approx"]
            axis.axvline(stop_px, color="tab:red", linestyle="--", linewidth=1)
            axis.set_xlim(right=stop_px * 1.08)
    title = "One fixed noise ray | GT orbit square-root continuation"
    if termination:
        title += f" | real branch ends near {termination['failure_sigma_px_approx']:.2f} px"
    figure.suptitle(title)
    figure.savefig(target, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--levels", default=",".join(str(value) for value in DEFAULT_LEVELS))
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "output" / "noise_continuation")
    parser.add_argument("--no-root-audit", action="store_true")
    args = parser.parse_args()
    levels = tuple(float(value) for value in args.levels.split(","))
    if not levels or levels[0] != 0. or any(a >= b for a, b in zip(levels, levels[1:])):
        parser.error("levels must start at 0 and increase strictly")
    metadata, records = run(args.seed, levels, args.output, not args.no_root_audit)
    print("scale_px=%.3f orbit=%d omitted_pair_index=%d" %
          (metadata["scale_px"], metadata["orbit_index"], metadata["omitted_pair_index"]))
    print("sigma_px   phi_error_deg   omitted_residual   reprojection_px   snapshot_distance")
    for record in records:
        print("%8.4f   %+13.6f   %16.6g   %15.6g   %g" % (
            record["sigma_px"], record["phi_error_deg"],
            record["omitted_residual"], record["reprojection_rms_px"],
            record.get("snapshot_nearest_root_distance", math.nan)))
    print("output:", args.output)
    if metadata["termination"]:
        print("branch termination:", metadata["termination"])


if __name__ == "__main__":
    main()
