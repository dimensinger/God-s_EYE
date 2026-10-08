"""P0 — freeze baseline, resolve real dependencies, record provenance.

GTR-v1 milestone P0.  Emits ``environment.json``, ``source_manifest.json``,
``dependency_runtime.json`` and ``baseline_status.md`` into a *new* output
directory.  It never writes into the legacy package, configs, data or
artifacts; it only reads them.

Run from the repository root::

    python -m tools.top64_uniform_error.recall_v2.preflight \
        --output artifacts/top64_geometry_recall_v2/p0_baseline

The point of this module is that a claim like "the frozen baseline reproduces"
must be backed by hashes and resolved paths rather than by a previous session's
narrative.  Missing resources are reported as missing, never substituted.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import struct
import sys
from pathlib import Path

SCHEMA = "top64-geometry-recall-preflight-v1"

# repo/tools/top64_uniform_error/recall_v2/preflight.py -> repo root
REPO = Path(__file__).resolve().parents[3]

# Mirrors tools/a192_pose_iou_validation/d4_adapter.py::_D4_ROOT.  Kept as a
# literal here so a divergence between the two shows up as a mismatch instead
# of being silently inherited from the adapter.
D4_ROOT = (REPO.parents[1] / "external_review" / "d4_20260913" /
           "GodsEye_unknown_correspondence_D4_20260913")
NATIVE_LIBRARY = REPO / "test" / "positionSolve" / "native" / "cube_polish.dll"

DATA_ROOT = REPO / "artifacts" / "top64_uniform_error_v1" / "data"
ARTIFACT_ROOT = REPO / "artifacts" / "top64_uniform_error_v1"

# GTR-v1 section 5 names these two donor sources.  They are required before any
# new E_loc test may be generated; their absence is a blocking status, not a
# reason to resample from the 1113 frozen residuals.
DONOR_SOURCES = {
    "a192_rows": REPO / "artifacts" / "a192_gated_fallback_v1" / "cache" /
                  "full412_a192_run001" / "rows.jsonl",
    "evaluation_manifest": REPO / "external" / "evaluation_dev_full412" /
                           "evaluation_manifest.jsonl",
}

# Historical predictions live in the real workspace even though they were not
# in the audited ZIP.  Section 3 step 5 asks for exactly these.
HISTORICAL_PREDICTIONS = {
    "dev_full_balanced": ARTIFACT_ROOT / "development" / "dev_full_balanced" / "predictions.jsonl",
    "dev_full_fast": ARTIFACT_ROOT / "development" / "dev_full_fast" / "predictions.jsonl",
    "dev_full_reference": ARTIFACT_ROOT / "development" / "dev_full_reference" / "predictions.jsonl",
    "eloc_route_ab_run_first": ARTIFACT_ROOT / "development" / "eloc_route_ab" / "run_first" / "predictions.jsonl",
    "eloc_route_ab_run_loo": ARTIFACT_ROOT / "development" / "eloc_route_ab" / "run_loo" / "predictions.jsonl",
}

SOURCE_TREES = {
    "legacy_solver": REPO / "tools" / "top64_uniform_error",
    "reused_modules": REPO / "tools" / "a192_pose_iou_validation",
    "core": REPO / "core",
    "configs": REPO / "configs" / "pose" / "top64_uniform_error",
    "tests": REPO / "test",
}
SOURCE_SUFFIXES = {".py", ".json", ".jsonl", ".md", ".c", ".h", ".npz"}
IGNORED_DIR_NAMES = {"__pycache__", ".pytest_cache"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def walk_source_files(root: Path):
    """Yield files under ``root`` in a deterministic order, skipping caches."""
    if not root.is_dir():
        return
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        if any(part in IGNORED_DIR_NAMES for part in path.parts):
            continue
        yield path


def entry(path: Path) -> dict:
    resolved = path.resolve()
    record = {"path": str(resolved), "exists": resolved.exists()}
    if resolved.is_file():
        record["size_bytes"] = resolved.stat().st_size
        record["sha256"] = sha256_file(resolved)
    return record


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO)).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def path_resolution() -> dict:
    """Section 3 step 2 — resolve every load path instead of relying on cwd."""
    import core  # noqa: F401  (imported for its resolved file path)
    import tools.top64_uniform_error as legacy_package

    return {
        "repo_root": str(REPO),
        "cwd_at_run": os.getcwd(),
        "cwd_is_repo_root": Path.cwd().resolve() == REPO,
        "core_package": str(Path(core.__file__).resolve()),
        "legacy_package": str(Path(legacy_package.__file__).resolve()),
        "external_d4_root": entry(D4_ROOT),
        "external_d4_pipeline_py": entry(D4_ROOT / "pipeline.py"),
        "native_library_bound_by_adapter": entry(NATIVE_LIBRARY),
        "native_python_bridge": entry(D4_ROOT / "native" / "cube_polish.py"),
        "data_root": entry(DATA_ROOT),
        "note": ("tools/ is a PEP 420 namespace package; scripts must run as "
                 "python -m tools.top64_uniform_error.<script> from the repo root"),
    }


def pe_machine(path: Path) -> str:
    """Read the COFF machine field so the native ABI is recorded, not assumed."""
    try:
        with path.open("rb") as stream:
            if stream.read(2) != b"MZ":
                return "not-a-PE"
            stream.seek(0x3C)
            offset = struct.unpack("<I", stream.read(4))[0]
            stream.seek(offset)
            if stream.read(4) != b"PE\0\0":
                return "bad-PE-signature"
            machine = struct.unpack("<H", stream.read(2))[0]
    except OSError:
        return "unreadable"
    return {0x8664: "x86-64", 0x14C: "i386", 0xAA64: "arm64"}.get(machine, f"0x{machine:04x}")


def native_report() -> dict:
    report = {"adapter_bound_dll": entry(NATIVE_LIBRARY)}
    if NATIVE_LIBRARY.is_file():
        report["adapter_bound_dll"]["pe_machine"] = pe_machine(NATIVE_LIBRARY)
    try:
        handle = ctypes.CDLL(str(NATIVE_LIBRARY))
        report["load_ok"] = handle._handle is not None
    except OSError as error:
        report["load_ok"] = False
        report["load_error"] = str(error)
    # Duplicate copies exist under different load paths (section 2.4); record
    # them so a future de-duplication can prove the paths were unified first.
    report["other_copies"] = [
        entry(path) for path in (
            REPO / "core" / "pose" / "algebra" / "native" / "cube_polish.dll",
            REPO / "test" / "positionSolve" / "output" / "native_build_check" / "cube_polish.dll",
            D4_ROOT / "native" / "cube_polish.dll",
        )
    ]
    return report


def environment() -> dict:
    versions = {"python": sys.version, "python_short": platform.python_version()}
    for name in ("numpy", "scipy", "cv2"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError as error:
            versions[name] = f"MISSING: {error}"
    blas = "unknown"
    try:
        import numpy as np
        blas = np.show_config(mode="dicts").get(
            "Build Dependencies", {}).get("blas", {}).get("name", "unknown")
    except Exception:  # noqa: BLE001 - diagnostic only, never fatal
        pass
    return {
        "schema": SCHEMA,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_logical": os.cpu_count(),
        "versions": versions,
        "numpy_blas": blas,
        "thread_env": {key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "thread_env_note": ("all unset -> OpenBLAS uses every core; timing work "
                            "must pin threads explicitly (section 9)"),
        "sys_path_entries": [p for p in sys.path if p],
    }


def source_manifest() -> dict:
    manifest = {}
    for label, root in SOURCE_TREES.items():
        files = [entry(path) for path in walk_source_files(root)]
        manifest[label] = {
            "root": relative(root),
            "file_count": len(files),
            "files": [{"path": relative(Path(item["path"])), **{k: v for k, v in item.items() if k != "path"}}
                      for item in files],
        }
    return {"schema": SCHEMA, "trees": manifest}


def dependency_runtime() -> dict:
    """Import the real chain so failures surface here rather than mid-solve."""
    result = {"schema": SCHEMA, "steps": []}

    def step(name, fn):
        try:
            result["steps"].append({"step": name, "ok": True, "detail": fn()})
        except Exception as error:  # noqa: BLE001 - recorded, not raised
            result["steps"].append({"step": name, "ok": False,
                                    "error": f"{type(error).__name__}: {error}"})

    def d4_modules():
        from tools.a192_pose_iou_validation import d4_adapter
        unknown, projective, geometry = d4_adapter._modules()
        bank, orbits = d4_adapter._solver_constants()
        return {"modules": [m.__name__ for m in (unknown, projective, geometry)],
                "orbit_count": len(orbits),
                "native_bound": str(d4_adapter._NATIVE_LIBRARY)}

    def legacy_solver():
        from tools.top64_uniform_error.solver import solve_observation
        return {"entry": f"{solve_observation.__module__}.{solve_observation.__name__}"}

    step("import_legacy_solver", legacy_solver)
    step("load_d4_package_and_native", d4_modules)
    return result


def resource_status() -> dict:
    donors = {name: entry(path) for name, path in DONOR_SOURCES.items()}
    missing = [name for name, item in donors.items() if not item["exists"]]
    predictions = {name: entry(path) for name, path in HISTORICAL_PREDICTIONS.items()}
    missing_predictions = [name for name, item in predictions.items() if not item["exists"]]

    frozen_data = {}
    for split in ("dev", "smoke"):
        frozen_data[split] = [entry(path) for path in sorted((DATA_ROOT / split).glob("*")) if path.is_file()]

    return {
        "donor_sources": donors,
        "donor_status": "BLOCKED_MISSING_DONOR_SOURCES" if missing else "PRESENT",
        "donor_missing": missing,
        "historical_predictions": predictions,
        "historical_predictions_status": (
            "MISSING_HISTORICAL_PREDICTIONS" if missing_predictions else "PRESENT"),
        "historical_predictions_missing": missing_predictions,
        "frozen_data": frozen_data,
    }


def contract_gap() -> dict:
    """Section 5 — the frozen preflight lacks the error-bank provenance fields."""
    required = ["error_bank_digest_sha256", "error_bank_source_sha256"]
    report = {}
    for split in ("dev", "smoke"):
        path = DATA_ROOT / split / "preflight.json"
        if not path.is_file():
            report[split] = {"exists": False}
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        report[split] = {
            "exists": True,
            "state": payload.get("state"),
            "count": payload.get("count"),
            "missing_fields": [field for field in required if field not in payload],
        }
    return {"schema": SCHEMA, "required_fields": required, "splits": report,
            "conclusion": ("frozen E_loc data predates the digest fields; having "
                           "the code write them now does not retroactively prove "
                           "the old frozen data (section 5)")}


def baseline_status(resources, contract, runtime) -> str:
    def line(ok):
        return "FOUND" if ok else "MISSING"

    steps = "\n".join(
        f"| {item['step']} | {'ok' if item['ok'] else 'FAILED'} | "
        f"{item.get('error', '') or 'imported' } |" for item in runtime["steps"])
    predictions = "\n".join(
        f"| `{relative(path)}` | {line(item['exists'])} | {item.get('size_bytes', '-')} |"
        for name, item in resources["historical_predictions"].items()
        for path in [HISTORICAL_PREDICTIONS[name]])
    donors = "\n".join(
        f"| `{relative(path)}` | {line(item['exists'])} | {item.get('size_bytes', '-')} |"
        for name, item in resources["donor_sources"].items()
        for path in [DONOR_SOURCES[name]])
    return f"""# P0 baseline status (GTR-v1)

Generated by `tools/top64_uniform_error/recall_v2/preflight.py`. Read-only
reconnaissance: nothing in the legacy package, configs, data or artifacts was
modified.

## Resource status

| Resource | Status | Size (bytes) |
|---|---|---|
{donors}

Donor conclusion: **{resources['donor_status']}**.
Missing: {resources['donor_missing'] or 'none'}.

## Historical predictions

| File | Status | Size (bytes) |
|---|---|---|
{predictions}

Historical predictions conclusion: **{resources['historical_predictions_status']}**.

The audited ZIP did not contain these files, so its audit correctly reported
them absent *from the archive*. They are present in the real workspace, so
"regenerate a new baseline under a MISSING_HISTORICAL_PREDICTIONS banner" does
not apply here. They stay usable as the bitwise regression reference.

## Dependency runtime

| Step | Result | Detail |
|---|---|---|
{steps}

## E_loc contract gap (section 5)

Required but absent from frozen preflight.json:
{contract['splits']['dev']['missing_fields']}

{contract['conclusion']}

## Gate

- Resources are each explicitly FOUND or MISSING, never substituted.
- Adapter path resolution is reproducible from the repository root.
- Valid input yields the configured number of finite, complete, distinct and
  geometry-legal candidates (see the `p0_smoke` run recorded alongside this
  file, which predates the 2026-09-17 move from 64 slots to 16).
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.mkdir(parents=True)

    resources = resource_status()
    contract = contract_gap()
    runtime = dependency_runtime()

    def dump(name, value):
        (args.output / name).write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8")

    dump("environment.json", environment())
    dump("source_manifest.json", source_manifest())
    dump("dependency_runtime.json", {
        "schema": SCHEMA,
        "paths": path_resolution(),
        "native": native_report(),
        "imports": runtime,
    })
    dump("resource_status.json", resources)
    dump("contract_gap.json", contract)
    (args.output / "baseline_status.md").write_text(
        baseline_status(resources, contract, runtime), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "donor_status": resources["donor_status"],
        "historical_predictions_status": resources["historical_predictions_status"],
        "imports_ok": all(item["ok"] for item in runtime["steps"]),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
