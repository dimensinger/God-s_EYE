"""统计68种角点身份系统的单项式支持类别及其 D4 轨道关系。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import camera_matrix  # noqa: E402
from cube_2x2_polynomial import PAIR_ORDER, build_corner_quotient_system  # noqa: E402
from cube_pnp_polynomial import QuadraticPolynomialSystem  # noqa: E402
from cube_pnp_identity_fixtures import generate_identity_fixtures  # noqa: E402
from cube_pnp_prototype import model_points  # noqa: E402
from cube_pnp_symmetry import CUBE_Z_SYMMETRIES  # noqa: E402


def _equation_support(system, equation: int) -> tuple[tuple[int, ...], ...]:
    variable_count = len(system.variable_names)
    monomials = set()
    for i in range(variable_count):
        for j in range(i, variable_count):
            coefficient = system.quadratic[equation, i, j]
            if i != j:
                coefficient *= 2.0
            if coefficient != 0.0:
                exponent = [0] * variable_count
                exponent[i] += 1
                exponent[j] += 1
                monomials.add(tuple(exponent))
        if system.linear[equation, i] != 0.0:
            exponent = [0] * variable_count
            exponent[i] = 1
            monomials.add(tuple(exponent))
    if system.constant[equation] != 0.0:
        monomials.add((0,) * variable_count)
    return tuple(sorted(monomials))


def _support_signature(system) -> tuple[tuple[tuple[int, ...], ...], ...]:
    return tuple(_equation_support(system, equation) for equation in range(6))


def _signature_id(signature) -> str:
    payload = json.dumps(signature, separators=(",", ":"))
    return hashlib.sha1(payload.encode()).hexdigest()[:10]


def _d4_orbit_key(layout: tuple[int, ...]) -> tuple[int, ...]:
    return min(
        tuple(sorted(int(symmetry.corner_permutation[index]) for index in layout))
        for symmetry in CUBE_Z_SYMMETRIES
    )


def _permutation_normalized_signature(pixels, refs, K):
    signatures = []
    for permutation in itertools.permutations(range(4)):
        permuted_pixels = pixels[list(permutation)]
        permuted_refs = tuple(refs[index] for index in permutation)
        system = build_corner_quotient_system(
            permuted_pixels, permuted_refs, K, omit_pair=PAIR_ORDER[0]
        )
        signatures.append(_support_signature(system))
    return min(signatures)


def _write_generic_union(path: Path, union_support) -> None:
    rng = np.random.default_rng(20260912)
    quadratic = np.zeros((6, 6, 6))
    linear = np.zeros((6, 6))
    constant = np.zeros(6)
    for equation, support in enumerate(union_support):
        for exponent in support:
            degree = sum(exponent)
            if equation == 5:
                coefficient = -1.0 if degree == 0 else 1.0
            else:
                coefficient = float(rng.uniform(0.5, 1.5))
                if rng.random() < 0.5:
                    coefficient = -coefficient
            if degree == 0:
                constant[equation] = coefficient
            elif degree == 1:
                linear[equation, exponent.index(1)] = coefficient
            elif degree == 2:
                indices = [i for i, power in enumerate(exponent) for _ in range(power)]
                i, j = indices
                quadratic[equation, i, j] += coefficient if i == j else coefficient / 2.0
                if i != j:
                    quadratic[equation, j, i] += coefficient / 2.0
            else:
                raise RuntimeError("union system must remain quadratic")
    QuadraticPolynomialSystem(
        quadratic=quadratic,
        linear=linear,
        constant=constant,
        variable_names=("lambda0", "lambda1", "lambda2", "lambda3", "c", "s"),
    ).write_sparse_text(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=Path(__file__).resolve().parent / "output" / "cube_2x2_support_audit",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = generate_identity_fixtures()[::4]
    K = camera_matrix(800, 720)
    records = []
    signatures = {}
    normalized_signatures = {}
    orbit_keys = sorted({_d4_orbit_key(tuple(ref.index for ref in item.corner_refs))
                         for item in fixtures})
    orbit_ids = {key: index for index, key in enumerate(orbit_keys)}
    union_support = [set() for _ in range(6)]
    for fixture in fixtures:
        pixels, _ = cv2.projectPoints(
            model_points(fixture.corner_refs, fixture.theta1_deg, fixture.theta2_deg),
            fixture.rvec, fixture.tvec, K, None,
        )
        system = build_corner_quotient_system(
            pixels.reshape(-1, 2), fixture.corner_refs, K, omit_pair=PAIR_ORDER[0]
        )
        signature = _support_signature(system)
        normalized_signature = _permutation_normalized_signature(
            pixels.reshape(-1, 2), fixture.corner_refs, K
        )
        signature_id = _signature_id(signature)
        normalized_id = _signature_id(normalized_signature)
        signatures[signature_id] = signature
        normalized_signatures[normalized_id] = normalized_signature
        for equation, support in enumerate(signature):
            union_support[equation].update(support)
        layout = tuple(ref.index for ref in fixture.corner_refs)
        records.append({
            "layout": layout,
            "distribution": fixture.category,
            "support_id": signature_id,
            "normalized_support_id": normalized_id,
            "d4_orbit": orbit_ids[_d4_orbit_key(layout)],
            "equation_term_counts": [len(item) for item in signature],
            "total_terms": sum(len(item) for item in signature),
        })

    support_ids = sorted(signatures)
    normalized_ids = sorted(normalized_signatures)
    support_class = {support_id: index for index, support_id in enumerate(support_ids)}
    normalized_class = {
        support_id: index for index, support_id in enumerate(normalized_ids)
    }
    for record in records:
        record["support_class"] = support_class[record["support_id"]]
        record["normalized_support_class"] = normalized_class[
            record["normalized_support_id"]
        ]
        record["layout"] = list(record["layout"])
    support_to_orbits = defaultdict(set)
    orbit_to_supports = defaultdict(set)
    normalized_to_orbits = defaultdict(set)
    orbit_to_normalized = defaultdict(set)
    for record in records:
        support_to_orbits[record["support_class"]].add(record["d4_orbit"])
        orbit_to_supports[record["d4_orbit"]].add(record["support_class"])
        normalized_to_orbits[record["normalized_support_class"]].add(record["d4_orbit"])
        orbit_to_normalized[record["d4_orbit"]].add(record["normalized_support_class"])
    summary = {
        "layout_count": len(records),
        "raw_support_class_count": len(support_ids),
        "permutation_normalized_support_class_count": len(normalized_ids),
        "d4_orbit_count": len(orbit_ids),
        "union_equation_term_counts": [len(item) for item in union_support],
        "support_to_d4_orbits": {
            str(key): sorted(value) for key, value in support_to_orbits.items()
        },
        "d4_orbit_to_supports": {
            str(key): sorted(value) for key, value in orbit_to_supports.items()
        },
        "normalized_support_to_d4_orbits": {
            str(key): sorted(value) for key, value in normalized_to_orbits.items()
        },
        "d4_orbit_to_normalized_supports": {
            str(key): sorted(value) for key, value in orbit_to_normalized.items()
        },
    }
    payload = {
        "summary": summary,
        "support_classes": {
            str(support_class[key]): {
                "support_id": key,
                "equation_supports": signatures[key],
            }
            for key in support_ids
        },
        "normalized_support_classes": {
            str(normalized_class[key]): {
                "support_id": key,
                "equation_supports": normalized_signatures[key],
            }
            for key in normalized_ids
        },
        "records": records,
    }
    _write_generic_union(args.output / "generic_union_system.txt", union_support)
    (args.output / "support_signatures.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output / "support_signatures.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fieldnames = [
            "layout", "distribution", "support_class",
            "normalized_support_class", "d4_orbit", "total_terms",
            "equation_term_counts",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: record[key] for key in fieldnames} for record in records)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
