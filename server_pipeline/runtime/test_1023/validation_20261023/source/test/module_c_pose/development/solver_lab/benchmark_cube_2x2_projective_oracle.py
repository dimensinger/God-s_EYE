"""Replay unchanged frozen homotopy systems; retrack changed square systems.

Every current system, target, selected omitted equation, candidate root, and
oracle root is retained. Replayed roots must satisfy the current square system.
This correctness command reports no solver latency benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from benchmark_cube_2x2_fixed_templates import cases, complete_roots, set_error, system_and_target
from cube_2x2_all_roots import _parse_batch_output
from cube_2x2_projective_template import solve_projective_template_full


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def square_residual(system, roots, omitted):
    keep = [i for i in range(7) if i != omitted]
    return np.max(np.abs(np.einsum("bi,kij,bj->bk", roots, system.quadratic[keep], roots)
                         + roots @ system.linear[keep].T + system.constant[keep]))


def candidate_hashes():
    from native.cube_polish import DEFAULT_LIBRARY
    paths = [HERE / "cube_2x2_projective_template.py",
             HERE / "reference" / "cube_2x2_projective_templates.npz",
             HERE / "native" / "cube_polish.py", HERE / "native" / "cube_polish.c",
             HERE / "native" / "cube_polish.h", DEFAULT_LIBRARY,
             HERE / "cube_2x2_all_roots.jl", Path(__file__).resolve()]
    return {str(p.relative_to(REPO)).replace("\\", "/"): sha256(p) for p in paths}


def recheck_candidate(output):
    """Reuse this command's oracle evidence after an implementation-only change."""
    source_before = candidate_hashes()
    payload = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))
    prior_hash = sha256(output / "benchmark.json")
    expected_hashes = json.loads((output / "artifacts_sha256.json").read_text(encoding="utf-8"))
    for name in ("roots.npz", "systems.npz"):
        if sha256(output / name) != expected_hashes[name]:
            raise RuntimeError(f"saved oracle artifact {name} checksum differs")
    with np.load(output / "roots.npz", allow_pickle=False) as data:
        roots_archive = {name: data[name].copy() for name in data.files}
    with np.load(output / "systems.npz", allow_pickle=False) as data:
        for i, fixture in enumerate(cases()):
            system, target, _ = system_and_target(fixture)
            for name in ("quadratic", "linear", "constant"):
                if not np.array_equal(getattr(system, name), data[f"{name}_{i}"]):
                    raise RuntimeError(f"current system {i} differs; a fresh oracle is required")
            result, detail = solve_projective_template_full(system, native=True)
            if detail.omitted_equation != int(data[f"omitted_{i}"]):
                raise RuntimeError(f"current omitted equation {i} differs; a fresh oracle is required")
            oracle = roots_archive[f"oracle_{i}"]
            square_error = set_error(result.roots, oracle)
            complete_error = set_error(complete_roots(system, result.roots), complete_roots(system, oracle))
            gt_error = float(np.min(np.linalg.norm(result.roots-target, axis=1) /
                            (1 + np.maximum(np.linalg.norm(result.roots, axis=1), np.linalg.norm(target)))))
            record = payload["records"][i]
            if record["index"] != i or record["label"] != fixture.label:
                raise RuntimeError("saved fixture order mismatch")
            record.update(template=detail.template_id, attempts=detail.attempts,
                          permutation=detail.permutation, square_set_error=square_error,
                          complete_set_error=complete_error, gt_error=gt_error,
                          passed=bool(square_error < 1e-7 and complete_error < 1e-7 and gt_error < 1e-7
                                      and len(result.roots) == 32 and record["failed_paths"] == 0))
            roots_archive[f"projective_{i}"] = result.roots
    if candidate_hashes() != source_before:
        raise RuntimeError("candidate source or library changed while validation was running")
    payload["summary"].update(passed=sum(r["passed"] for r in payload["records"]),
        square_set_error_max=max(r["square_set_error"] for r in payload["records"]),
        complete_set_error_max=max(r["complete_set_error"] for r in payload["records"]))
    payload["provenance"].update(source_sha256=source_before,
        candidate_rechecked_against_identical_saved_systems=True, previous_report_sha256=prior_hash)
    np.savez_compressed(output / "roots.npz", **roots_archive)
    (output / "benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output / "artifacts_sha256.json").write_text(json.dumps({name: sha256(output/name)
        for name in ("benchmark.json", "roots.npz", "systems.npz")}, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2), flush=True)
    if payload["summary"]["passed"] != len(payload["records"]):
        raise SystemExit("projective/homotopy candidate recheck failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--julia-bin", type=Path)
    parser.add_argument("--julia-project", type=Path, default=HERE / "julia")
    parser.add_argument("--julia-depot", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "output" / "projective_v1_oracle")
    parser.add_argument("--reference", type=Path, default=HERE / "reference" / "fixed_template_validation_20260910.json")
    parser.add_argument("--reference-roots", type=Path, default=HERE / "reference" / "fixed_template_oracle_roots_20260910.npz")
    parser.add_argument("--retrack-all", action="store_true")
    parser.add_argument("--recheck-candidate", action="store_true",
                        help="reuse this output's roots only after exact system/omission equality checks")
    args = parser.parse_args()
    if args.recheck_candidate:
        recheck_candidate(args.output)
        return
    source_before = candidate_hashes()
    args.output.mkdir(parents=True, exist_ok=True)
    systems_directory = args.output / "systems"
    systems_directory.mkdir(exist_ok=True)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if sha256(args.reference_roots) != reference["oracle_roots_sha256"]:
        raise RuntimeError("frozen oracle archive SHA-256 mismatch")
    frozen_records = reference["reports"]["homotopy_272"]["records"]
    source_names = ("test/module_c_pose/development/solver_lab/cube_2x2_polynomial.py",
                    "test/module_c_pose/development/solver_lab/cube_pnp_identity_fixtures.py")
    source_checks = {name: sha256(REPO / name) == reference["source_sha256"][name]
                     for name in source_names}
    if not all(source_checks.values()):
        raise RuntimeError("fixture/system builder differs from frozen oracle provenance; use a fresh oracle protocol")
    fixtures = cases()
    systems, results, details, targets = [], [], [], []
    paths, oracle_roots, oracle_stats, oracle_source = [], {}, {}, {}
    fresh_indices = []
    system_archive = {}
    with np.load(args.reference_roots, allow_pickle=False) as frozen:
        for i, fixture in enumerate(fixtures):
            system, target, pixels = system_and_target(fixture)
            result, detail = solve_projective_template_full(system, native=True)
            systems.append(system)
            results.append(result)
            details.append(detail)
            targets.append(target)
            path = systems_directory / f"system_{i:04d}.txt"
            system.write_sparse_text(path)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(f"# OMIT_DISTANCE {detail.omitted_equation + 1}\n")
            paths.append(path)
            system_archive.update({f"quadratic_{i}": system.quadratic,
                                   f"linear_{i}": system.linear,
                                   f"constant_{i}": system.constant,
                                   f"target_{i}": target,
                                   f"pixels_{i}": pixels,
                                   f"omitted_{i}": np.asarray(detail.omitted_equation)})
            prior = frozen_records[i]
            if prior["index"] != i or prior["label"] != fixture.label:
                raise RuntimeError("frozen fixture order does not match current order")
            if args.retrack_all or detail.omitted_equation != prior["omitted"]:
                fresh_indices.append(i)
                continue
            roots = frozen[f"oracle_{i}"].copy()
            error = square_residual(system, roots, detail.omitted_equation)
            if len(roots) != 32 or not np.all(np.isfinite(roots)) or error > 1e-7:
                raise RuntimeError(f"frozen roots do not satisfy current square system {i}: {error}")
            oracle_roots[i] = roots
            oracle_stats[i] = dict(failed_paths=prior["failed_paths"], at_infinity=prior["at_infinity"], singular=prior["singular"])
            oracle_source[i] = "frozen_homotopy_replay"
    (args.output / "systems_all.txt").write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")
    np.savez_compressed(args.output / "systems.npz", **system_archive)
    command = None
    if fresh_indices:
        if args.julia_bin is None or args.julia_depot is None:
            raise RuntimeError(f"changed square systems {fresh_indices} require --julia-bin and --julia-depot")
        manifest = args.output / "systems_retracked.txt"
        manifest.write_text("\n".join(str(paths[i]) for i in fresh_indices) + "\n", encoding="utf-8")
        command = [str(args.julia_bin.resolve()), "--project=" + str(args.julia_project.resolve()),
                   str(HERE / "cube_2x2_all_roots.jl"), "--system-list", str(manifest.resolve())]
        process = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                 env=dict(os.environ, JULIA_DEPOT_PATH=str(args.julia_depot.resolve())), timeout=1800)
        (args.output / "oracle_stdout.txt").write_text(process.stdout, encoding="utf-8")
        (args.output / "oracle_stderr.txt").write_text(process.stderr, encoding="utf-8")
        if process.returncode:
            raise RuntimeError(process.stderr[-6000:])
        stats, roots = _parse_batch_output(process.stdout, len(fresh_indices))
        for i, stat, root_set in zip(fresh_indices, stats, roots):
            oracle_roots[i] = np.asarray(root_set)
            oracle_stats[i] = dict(failed_paths=stat.paths_failed, at_infinity=stat.paths_at_infinity,
                                   singular=stat.singular_roots)
            oracle_source[i] = "julia_homotopy_retracked"
    records, root_archive = [], {}
    for i, (fixture, system, result, detail, target) in enumerate(zip(fixtures, systems, results, details, targets)):
        oracle = oracle_roots[i]
        square_error = set_error(result.roots, oracle)
        complete_candidate, complete_oracle = complete_roots(system, result.roots), complete_roots(system, oracle)
        complete_error = set_error(complete_candidate, complete_oracle)
        gt_error = float(np.min(np.linalg.norm(result.roots-target, axis=1) /
                        (1 + np.maximum(np.linalg.norm(result.roots, axis=1), np.linalg.norm(target)))))
        oracle_residual = float(square_residual(system, oracle, detail.omitted_equation))
        passed = (len(result.roots) == 32 and len(oracle) == 32 and square_error < 1e-7 and
                  complete_error < 1e-7 and gt_error < 1e-7 and oracle_residual < 1e-7 and
                  oracle_stats[i]["failed_paths"] == 0)
        records.append(dict(index=i, label=fixture.label, template=detail.template_id,
                            omitted=detail.omitted_equation, prior_omitted=frozen_records[i]["omitted"],
                            permutation=detail.permutation, attempts=detail.attempts,
                            oracle_source=oracle_source[i], square_count=len(oracle),
                            square_set_error=square_error, complete_count=len(complete_oracle),
                            complete_set_error=complete_error, gt_error=gt_error,
                            oracle_square_residual=oracle_residual, passed=bool(passed),
                            **oracle_stats[i]))
        root_archive[f"projective_{i}"] = result.roots
        root_archive[f"oracle_{i}"] = oracle
    np.savez_compressed(args.output / "roots.npz", **root_archive)
    provenance = dict(reference=str(args.reference.resolve()), reference_sha256=sha256(args.reference),
                      reference_roots=str(args.reference_roots.resolve()),
                      reference_roots_sha256=sha256(args.reference_roots), source_checks=source_checks,
                      julia_command=command,
                      source_sha256=source_before)
    if candidate_hashes() != source_before:
        raise RuntimeError("candidate source or library changed while validation was running")
    summary = dict(cases=len(records), passed=sum(r["passed"] for r in records),
                   frozen_replayed=len(records)-len(fresh_indices), retracked=len(fresh_indices),
                   retracked_indices=fresh_indices,
                   square_set_error_max=max(r["square_set_error"] for r in records),
                   complete_set_error_max=max(r["complete_set_error"] for r in records),
                   oracle_square_residual_max=max(r["oracle_square_residual"] for r in records),
                   failed_paths=sum(r["failed_paths"] for r in records))
    payload = dict(summary=summary, provenance=provenance, records=records)
    (args.output / "benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (args.output / "artifacts_sha256.json").write_text(json.dumps({name: sha256(args.output/name)
        for name in ("benchmark.json", "roots.npz", "systems.npz")}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if summary["passed"] != summary["cases"]:
        raise SystemExit("projective/homotopy full-root set validation failed")


if __name__ == "__main__":
    main()
