"""Archive verified projective benchmark/oracle evidence without overwriting it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REFERENCE = HERE / "reference"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report_path = REFERENCE / "projective_template_validation_20260911.json"
    roots_path = REFERENCE / "projective_template_oracle_roots_20260911.npz"
    systems_path = REFERENCE / "projective_template_oracle_systems_20260911.npz"
    if any(p.exists() for p in (report_path, roots_path, systems_path)):
        raise FileExistsError("the dated validation snapshot already exists; do not overwrite evidence")
    reports = {}
    for label, directory in (("fixed_272", "fixed"), ("random_20260923", "random"),
                             ("random_20261007", "holdout"), ("random_20261019", "stress"),
                             ("python_ablation", "python")):
        path = HERE / "output" / ("projective_final_"+directory) / "benchmark.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["summary"]["passed"] != report["summary"]["cases"]:
            raise RuntimeError(f"failed correctness report: {label}")
        for name, digest in report["source_sha256"].items():
            if sha(HERE/name) != digest:
                raise RuntimeError(f"benchmark source or library changed: {label}/{name}")
        reports[label] = report
    oracle_dir = HERE / "output" / "projective_v1_oracle"
    oracle = json.loads((oracle_dir/"benchmark.json").read_text(encoding="utf-8"))
    if oracle["summary"]["passed"] != 272:
        raise RuntimeError("oracle gate is incomplete")
    for name, digest in oracle["provenance"]["source_sha256"].items():
        if sha(REPO/name) != digest:
            raise RuntimeError(f"oracle source or library changed: {name}")
    for name, digest in json.loads((oracle_dir/"artifacts_sha256.json").read_text()).items():
        if sha(oracle_dir/name) != digest:
            raise RuntimeError(f"oracle artifact changed: {name}")
    shutil.copyfile(oracle_dir/"roots.npz", roots_path)
    shutil.copyfile(oracle_dir/"systems.npz", systems_path)
    source_files = [HERE/name for name in reports["fixed_272"]["source_sha256"]]
    source_files += [HERE/"generate_cube_2x2_projective_templates.py",
                     HERE/"cube_2x2_projective_experiment.py",
                     HERE/"test_cube_2x2_projective_templates.py",
                     HERE/"review_cube_2x2_projective_charts.py",
                     HERE/"benchmark_cube_2x2_projective_oracle.py",
                     HERE/"freeze_cube_2x2_projective_validation.py"]
    metadata = json.loads((HERE/"native/cube_polish.build.json").read_text(encoding="utf-8"))
    if metadata["library_sha256"] != sha(HERE/"native/cube_polish.dll"):
        raise RuntimeError("build metadata does not match the tested DLL")
    payload = dict(schema_version=1, date="2026-09-11", cpu="13th Gen Intel(R) Core(TM) i5-13500H",
        scope="fixed correspondence, all 32 square-system roots, warm complete solver entry",
        reports=reports, oracle=oracle, native_build=metadata,
        source_sha256={str(p.relative_to(REPO)).replace("\\", "/"):sha(p) for p in source_files},
        oracle_roots=roots_path.name, oracle_roots_sha256=sha(roots_path),
        oracle_systems=systems_path.name, oracle_systems_sha256=sha(systems_path),
        julia_raw={p.name:p.read_text(encoding="utf-8") for p in oracle_dir.glob("julia_*.txt")},
        observed_regressions=dict(projective_unittests=9, fixed4_unittests=6,
            original_action_matrix_cases=2, native_frozen_cases=272,
            native_invalid_input_checks=True, all_passed=True))
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(dict(report=str(report_path), sha256=sha(report_path),
                         roots_sha256=sha(roots_path), systems_sha256=sha(systems_path)), indent=2))


if __name__ == "__main__":
    main()
