"""Offline structural block decomposition experiment; never alters frozen bank.

Maximum bipartite matching and SCC discovery run only in compile_blocks().
The online operation solves the same equations with a frozen block schedule.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy.linalg
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_bipartite_matching

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cube_2x2_fixed_template import FixedTemplateBank, reduced_coefficients
from generate_cube_2x2_fixed_templates import training_system


def compile_blocks(bank, template, parity, minimum_group=16):
    rows, columns = template["blocks"][parity]
    prefix = f"block{parity}_"
    pattern = np.zeros((rows, columns), dtype=bool)
    pattern.ravel()[bank.array(template, prefix + "dest")] = True
    matched = maximum_bipartite_matching(csr_matrix(pattern[:, :rows]), perm_type="column")
    if np.any(matched < 0):
        raise ValueError("structurally singular template")
    dependencies = pattern[:, matched]
    count, labels = connected_components(csr_matrix(dependencies), directed=True, connection="strong")
    # Select a topological order in which dependencies precede their users.
    todo = set(range(count))
    order = []
    while todo:
        for label in sorted(todo):
            members = np.flatnonzero(labels == label)
            dependency_labels = set(labels[np.flatnonzero(dependencies[members].any(axis=0))])
            if not (dependency_labels & (todo - {label})):
                order.append(members)
                todo.remove(label)
                break
        else:
            raise AssertionError("SCC condensation is cyclic")
    original_sizes = [len(group) for group in order]
    # Coalesce consecutive small SCCs to reduce Python/LAPACK call overhead.
    groups = []
    pending = []
    for members in order:
        if len(members) >= minimum_group:
            if pending:
                groups.append(np.concatenate(pending))
                pending = []
            groups.append(members)
        else:
            pending.append(members)
    if pending:
        groups.append(np.concatenate(pending))
    row_order = np.concatenate(groups)
    column_order = np.r_[matched[row_order], np.arange(rows, columns)]
    reordered = pattern[np.ix_(row_order, column_order)]
    sizes = [len(group) for group in groups]
    ends = np.cumsum([0] + sizes)
    for start, end in zip(ends[:-1], ends[1:]):
        assert not reordered[start:end, end:rows].any()
    destination_rows, destination_columns = np.divmod(bank.array(template, prefix + "dest"), columns)
    destination = np.argsort(row_order)[destination_rows] * columns + np.argsort(column_order)[destination_columns]
    return dict(rows=rows, columns=columns, row_order=row_order, column_order=column_order,
                destination=destination, source=bank.array(template, prefix + "source"),
                ends=ends, original_sizes=original_sizes, sizes=sizes,
                restore=np.argsort(column_order[:rows]))


def assemble(coefficients, schedule):
    matrix = np.zeros((schedule["rows"], schedule["columns"]))
    matrix.ravel()[schedule["destination"]] = coefficients.ravel()[schedule["source"]]
    matrix /= np.linalg.norm(matrix, axis=1)[:, None]
    return matrix


def solve_blocks(matrix, schedule):
    rows = schedule["rows"]
    representation = -matrix[:, rows:].copy()
    ends = schedule["ends"]
    for start, end in zip(ends[:-1], ends[1:]):
        if start:
            representation[start:end] -= matrix[start:end, :start] @ representation[:start]
        representation[start:end] = scipy.linalg.solve(
            matrix[start:end, start:end], representation[start:end],
            check_finite=False, overwrite_b=True, assume_a="gen")
    return representation[schedule["restore"]]


def solve_dense(matrix, schedule):
    rows = schedule["rows"]
    lu = scipy.linalg.lu_factor(matrix[:, :rows], check_finite=False)
    return scipy.linalg.lu_solve(lu, -matrix[:, rows:], check_finite=False)[schedule["restore"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=0, help="0 disables timing")
    parser.add_argument("--poses", type=int, default=2)
    parser.add_argument("--minimum-group", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "output" / "compression_experiment.json")
    args = parser.parse_args()
    bank = FixedTemplateBank()
    rng = np.random.default_rng(20260928)
    records = []
    for template in bank.metadata["templates"]:
        compiled = [compile_blocks(bank, template, parity, args.minimum_group) for parity in (0, 1)]
        record = dict(template=template["id"], blocks=[])
        for parity, schedule in enumerate(compiled):
            item = dict(rows=schedule["rows"], scc_sizes=schedule["original_sizes"],
                        grouped_sizes=schedule["sizes"], residuals=[], representation_errors=[],
                        dense_ms=[], blocks_ms=[], failures=[])
            record["blocks"].append(item)
        for pose in range(args.poses):
            system = training_system(template["layouts"][pose % len(template["layouts"])], rng)
            plan = next(plan for plan in bank.plans(system) if plan.signature == template["signature"])
            coefficients, _ = reduced_coefficients(system, plan)
            for schedule, item in zip(compiled, record["blocks"]):
                matrix = assemble(coefficients, schedule)
                dense = solve_dense(matrix, schedule)
                try:
                    compressed = solve_blocks(matrix, schedule)
                except np.linalg.LinAlgError as error:
                    item["failures"].append(str(error))
                    continue
                rows = schedule["rows"]
                ordered = compressed[np.argsort(schedule["restore"])]
                residual = np.max(np.abs(matrix[:, :rows] @ ordered + matrix[:, rows:])) / (1 + np.max(np.abs(ordered)))
                error = np.max(np.abs(compressed - dense)) / (1 + np.max(np.abs(dense)))
                item["residuals"].append(float(residual))
                item["representation_errors"].append(float(error))
                for _ in range(args.repeats):
                    started = time.perf_counter()
                    solve_dense(matrix, schedule)
                    item["dense_ms"].append((time.perf_counter() - started) * 1000)
                    started = time.perf_counter()
                    solve_blocks(matrix, schedule)
                    item["blocks_ms"].append((time.perf_counter() - started) * 1000)
        records.append(record)
        print(template["id"], [(v["rows"], v["grouped_sizes"], max(v["residuals"], default=None), v["failures"]) for v in record["blocks"]], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
