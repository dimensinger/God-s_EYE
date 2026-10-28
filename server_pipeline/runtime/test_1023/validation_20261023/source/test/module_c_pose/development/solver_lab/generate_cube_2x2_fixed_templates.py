"""离线生成小型固定消元模板族；训练姿态与272例验收种子独立。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import scipy.linalg

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from core.shared import camera_matrix
from cube_2x2_action_matrix import _macaulay_matrix, _ordered_rref
from cube_2x2_fixed_template import (DEFAULT_BANK, EXPONENTS, reduced_coefficients,
                                      reduction_plans)
from cube_2x2_polynomial import build_corner_quotient_system
from cube_pnp_identity_fixtures import enumerate_cross_layer_corner_sets
from cube_pnp_prototype import CubePointRef, model_points


def training_system(layout, rng):
    refs = tuple(CubePointRef("corner", i) for i in layout)
    pixels, _ = cv2.projectPoints(model_points(refs, *rng.uniform(-40, 40, 2)),
                                  rng.normal(size=3), np.array([0.2, -0.1, 14.0]),
                                  camera_matrix(800, 720), None)
    return build_corner_quotient_system(pixels.reshape(4, 2), refs, camera_matrix(800, 720))


def compile_template(system, plan, template_id):
    coefficients, _ = reduced_coefficients(system, plan)
    polynomials = [{e: float(c) for e, c, used in zip(EXPONENTS, row, mask) if used}
                   for row, mask in zip(coefficients, plan.support)]
    degrees = (2, 2, 2, 4) if plan.angle_rank == 2 else (2, 2, 2, 2)
    degree, quotient = (7, 32) if plan.angle_rank == 2 else (5, 16)
    matrix, monomials = _macaulay_matrix(polynomials, degrees, degree)
    matrix = matrix.real
    norms = np.linalg.norm(matrix, axis=1)
    nonzero = np.flatnonzero(norms > 0)
    normalized = matrix[nonzero] / norms[nonzero, None]
    _, r, rows = scipy.linalg.qr(normalized.T, pivoting=True, mode="economic")
    rank = matrix.shape[1] - quotient
    if abs(r[rank - 1, rank - 1]) < 1e-11:
        raise RuntimeError("training representative is numerically rank deficient")
    rows = nonzero[rows[:rank]]
    _, pivot, _ = _ordered_rref(matrix[rows], 1e-10)
    if len(pivot) != rank:
        raise RuntimeError("training pivot count mismatch")
    free = np.array([i for i in range(len(monomials)) if i not in set(pivot)])
    basis = [monomials[i] for i in free]
    lookup = {e: i for i, e in enumerate(monomials)}
    products = []
    for variable in range(4):
        products.append([lookup[tuple(power + (i == variable) for i, power in enumerate(e))]
                         for e in basis])
    # Compile only the chosen rows, using structural support (including zero training coefficients).
    from cube_2x2_action_matrix import _monomials
    row_descriptors = [(equation, multiplier) for equation, d in enumerate(degrees)
                       for multiplier in _monomials(degree - d)]
    destinations, sources = [], []
    for row_number, original_row in enumerate(rows):
        equation, multiplier = row_descriptors[original_row]
        for coefficient in np.flatnonzero(plan.support[equation]):
            e = EXPONENTS[coefficient]
            column = lookup[tuple(a + b for a, b in zip(e, multiplier))]
            destinations.append(row_number * len(monomials) + column)
            sources.append(equation * len(EXPONENTS) + coefficient)
    metadata = dict(id=template_id, signature=plan.signature, shape=[rank, len(monomials)],
                    degree=degree, quotient_dimension=quotient,
                    basis_max_degree=max(map(sum, basis)),
                    basis_signature=hashlib.sha1(repr(tuple(basis)).encode()).hexdigest()[:10])
    arrays = dict(rows=rows, pivot=pivot, free=free, products=products,
                  dest=destinations, source=sources, basis=basis)
    # 所有深度多项式都是偶总次数：Macaulay 系统精确分解为两个奇偶块。
    # 这个分块是离线结构操作，不是在线选行或数值秩判断。
    row_parity = np.array([sum(row_descriptors[r][1]) % 2 for r in rows])
    column_parity = np.array([sum(e) % 2 for e in monomials])
    metadata["blocks"] = []
    dest_rows, dest_columns = np.divmod(destinations, len(monomials))
    for parity in (0, 1):
        block_rows = np.flatnonzero(row_parity == parity)
        block_pivot = pivot[column_parity[pivot] == parity]
        block_free = free[column_parity[free] == parity]
        block_columns = np.r_[block_pivot, block_free]
        assert len(block_rows) == len(block_pivot)
        row_map = np.full(rank, -1)
        row_map[block_rows] = np.arange(len(block_rows))
        col_map = np.full(len(monomials), -1)
        col_map[block_columns] = np.arange(len(block_columns))
        use = row_parity[dest_rows] == parity
        assert np.all(column_parity[dest_columns[use]] == parity)
        prefix = f"block{parity}_"
        arrays[prefix + "dest"] = row_map[dest_rows[use]] * len(block_columns) + col_map[dest_columns[use]]
        arrays[prefix + "source"] = np.asarray(sources)[use]
        arrays[prefix + "pivot"] = block_pivot
        arrays[prefix + "free_basis"] = np.flatnonzero(column_parity[free] == parity)
        metadata["blocks"].append([len(block_rows), len(block_columns)])
    return metadata, {template_id + "_" + key: np.asarray(value, dtype=np.int32)
                      for key, value in arrays.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--seed", type=int, default=20260917)
    parser.add_argument("--variants", type=int, default=2)
    parser.add_argument("--support-families", type=int, default=2)
    args = parser.parse_args()
    if args.variants < 1 or args.support_families < 1:
        parser.error("--variants and --support-families must be positive")
    rng = np.random.default_rng(args.seed)
    groups = {}
    for layout in enumerate_cross_layer_corner_sets():
        system = training_system(layout, rng)
        signatures = list(dict.fromkeys(p.signature for p in reduction_plans(system)))[:args.support_families]
        for signature in signatures:
            group = groups.setdefault(signature, dict(layouts=[], representative=layout))
            group["layouts"].append(layout)
    arrays, templates = {}, []
    for number, (signature, group) in enumerate(sorted(groups.items())):
        for variant in range(args.variants):
            system = training_system(group["representative"], rng)
            plan = next(p for p in reduction_plans(system) if p.signature == signature)
            metadata, values = compile_template(system, plan, f"t{number:02d}v{variant}")
            metadata["layouts"] = group["layouts"]
            templates.append(metadata)
            arrays.update(values)
            arrays["support_" + signature] = plan.support
            print(metadata["id"], signature, metadata["shape"], len(group["layouts"]), flush=True)
    metadata = dict(format_version=3, training_seed=args.seed, depth_scale=16.0,
                    variants=args.variants, support_families=args.support_families,
                    calibration_seed=args.seed + 10000,
                    support_class_count=len(groups), templates=templates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, metadata=json.dumps(metadata), **arrays)
    # 离线比较两个规范支撑分支的可用性；只存支撑类优先级，不存身份路由。
    from cube_2x2_fixed_template import FixedTemplateBank, solve_fixed_template_full
    bank = FixedTemplateBank(args.output)
    scores = {}
    calibration_rng = np.random.default_rng(args.seed + 10000)
    for signature, group in sorted(groups.items()):
        bank.by_signature = {signature: [t for t in templates if t["signature"] == signature]}
        failures, attempts, count = 0, 0, 0
        for layout in group["layouts"]:
            for _ in range(2):
                count += 1
                system = training_system(layout, calibration_rng)
                try:
                    _, diagnostics = solve_fixed_template_full(system, bank=bank)
                    attempts += diagnostics.attempts
                except RuntimeError:
                    failures += 1
        scores[signature] = dict(cases=count, failures=failures, attempts=attempts)
    metadata["calibration"] = scores
    metadata["signature_order"] = sorted(scores, key=lambda s: (
        scores[s]["failures"] / scores[s]["cases"],
        scores[s]["attempts"] / scores[s]["cases"], s))
    # 预存所有模型几何系数/点排列对应的规范化结果；不保存 fixture 或姿态。
    from cube_2x2_fixed_template import PAIR_ORDER, PERMUTATIONS, _geometry_plans
    geometry_keys = set()
    for layout in enumerate_cross_layer_corner_sets():
        system = training_system(layout, calibration_rng)
        for permutation in PERMUTATIONS:
            equations = [PAIR_ORDER.index(tuple(sorted((permutation[i], permutation[j]))))
                         for i, j in PAIR_ORDER]
            geometry_keys.add(tuple(system.linear[equations, 4:6].ravel()) +
                              tuple(system.constant[equations]))
    routes = []
    for key in sorted(geometry_keys):
        entries = []
        for plan in _geometry_plans(key[:12], key[12:]):
            if plan.signature not in groups:
                continue
            entries.append(dict(permutation=plan.permutation, equations=plan.equations,
                                omitted=plan.omitted, angle_rank=plan.angle_rank,
                                null_rows=plan.null_rows.tolist(), recovery=plan.recovery.tolist(),
                                angle_null=None if plan.angle_null is None else plan.angle_null.tolist(),
                                signature=plan.signature))
        routes.append((key, entries))
    metadata["offline_geometry_count"] = len(routes)
    arrays["geometry_routes"] = np.asarray(json.dumps(routes, separators=(",", ":")))
    np.savez_compressed(args.output, metadata=json.dumps(metadata), **arrays)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(templates)} templates in {len(groups)} support classes: {args.output}")


if __name__ == "__main__":
    main()
