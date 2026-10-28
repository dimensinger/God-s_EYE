"""Content contract for recall_v2 runs.

GTR-v1 section 3 step 6: the legacy ``solve_dataset`` records only a glob of
``*.py`` in its *own* directory.  That misses the real dependency closure
(``tools.a192_pose_iou_validation`` + ``core``), the external D4 template bank
and the native kernel, so a run could be reproduced against a different solver
body and still look "contract-clean".

Here the closure is taken from ``sys.modules`` *after* the solver chain is
imported, which is what actually ran, rather than from a directory listing.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

SCHEMA = "top64-geometry-recall-contract-v1"

REPO = Path(__file__).resolve().parents[3]
D4_ROOT = (REPO.parents[1] / "external_review" / "d4_20260913" /
           "GodsEye_unknown_correspondence_D4_20260913")

# Referenced by tools/a192_pose_iou_validation/d4_adapter.py::_NATIVE_LIBRARY.
NATIVE_LIBRARY = REPO / "test" / "positionSolve" / "native" / "cube_polish.dll"

# Template banks the D4 solver loads at runtime.
EXTERNAL_ASSET_SUFFIXES = {".npz", ".dll", ".c", ".h", ".py"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path: Path) -> str:
    resolved = Path(path).resolve()
    for base in (REPO, D4_ROOT.parent.parent):
        try:
            return str(resolved.relative_to(base)).replace("\\", "/")
        except ValueError:
            continue
    return str(resolved)


def import_solver_chain():
    """Import exactly the modules a solve run uses, then freeze sys.modules."""
    from tools.top64_uniform_error.solver import solve_observation
    from tools.a192_pose_iou_validation import d4_adapter

    d4_adapter._modules()
    d4_adapter._solver_constants()
    return solve_observation


def runtime_dependency_closure() -> dict:
    """Hash every repository-local solver module the import chain loaded.

    Virtual-environment packages are excluded on purpose: hashing 600 site-package
    files would make the contract break whenever the venv is rebuilt, while saying
    nothing extra about the algorithm.  Third-party versions are pinned in
    ``environment`` instead.  What remains is the code that actually decides the
    candidates: ``core/`` and ``tools/``.
    """
    closure = {}
    for name, module in sorted(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        if not origin:
            continue
        path = Path(origin)
        if path.suffix not in (".py", ".pyd", ".so"):
            continue
        if not path.is_file():
            continue
        try:
            rel = path.resolve().relative_to(REPO)
        except ValueError:
            continue  # stdlib / site-packages
        if rel.parts and rel.parts[0].startswith(".venv"):
            continue
        closure[relative(path)] = sha256_file(path)
    return closure


def external_assets() -> dict:
    """External D4 template bank, sources and the native kernel."""
    assets = {}
    if D4_ROOT.is_dir():
        for path in sorted(D4_ROOT.rglob("*")):
            if path.is_file() and path.suffix in EXTERNAL_ASSET_SUFFIXES:
                if "__pycache__" in path.parts:
                    continue
                assets[relative(path)] = {
                    "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    if NATIVE_LIBRARY.is_file():
        assets[relative(NATIVE_LIBRARY)] = {
            "sha256": sha256_file(NATIVE_LIBRARY),
            "size_bytes": NATIVE_LIBRARY.stat().st_size,
            "role": "native kernel bound by d4_adapter",
        }
    return assets


def input_contract(input_path: Path) -> dict:
    rows = [json.loads(line) for line in
            input_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    frame_keys = [row.get("frame_key") for row in rows]
    counts = Counter(frame_keys)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    return {
        "path": str(input_path.resolve()),
        "sha256": sha256_file(input_path),
        "row_count": len(rows),
        # Ordered key digest: catches a reordered or substituted input that
        # happens to keep the same row count.
        "frame_keys_sha256": hashlib.sha256(
            "\n".join(str(key) for key in frame_keys).encode("utf-8")).hexdigest(),
        "duplicate_frame_keys": duplicates,
    }


def package_versions() -> dict:
    versions = {}
    for name in ("numpy", "scipy", "cv2"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError as error:
            versions[name] = f"MISSING: {error}"
    return versions


def build_contract(input_path: Path, config_path: Path, offset: int, stride: int,
                   limit: int | None) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return {
        "schema": SCHEMA,
        "created_unix": time.time(),
        "input": input_contract(input_path),
        "config": {
            "path": str(config_path.resolve()),
            "sha256": sha256_file(config_path),
            "value": config,
        },
        "selection": {"offset": offset, "stride": stride, "limit": limit},
        "dependency_closure": runtime_dependency_closure(),
        "external_assets": external_assets(),
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "packages": package_versions(),
        },
        "note": ("dependency_closure is the runtime import closure of "
                 "repository-local solver code, not a same-directory glob"),
    }


def verify_against(contract_path: Path, fresh: dict) -> list[str]:
    """Return the mismatch list between a stored contract and a fresh one.

    Timestamps and absolute output paths are ignored; hashes are not.
    """
    stored = json.loads(contract_path.read_text(encoding="utf-8"))
    mismatches = []
    for key in ("input", "config", "selection", "dependency_closure", "external_assets"):
        if stored.get(key) != fresh.get(key):
            mismatches.append(key)
    return mismatches
