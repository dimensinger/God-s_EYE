"""Verified loader for the packaged fixed-template algebraic backend.

All executable modules and numerical resources live below this package.  The
loader validates their frozen sizes and SHA-256 digests before importing the
solver, and never mutates ``sys.path`` or reaches into the research test tree.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import scipy


DEFAULT_MANIFEST = Path(__file__).with_name("production_backend_manifest.json")


class BackendManifestError(RuntimeError):
    """The packaged backend is missing, modified, or runtime-incompatible."""


@dataclass(frozen=True)
class BackendArtifact:
    path: str
    size: int
    sha256: str
    role: str


@dataclass(frozen=True)
class BackendProvenance:
    backend_id: str
    bridge_status: str
    manifest_path: str
    manifest_sha256: str
    repository_root: str
    numpy_version: str
    scipy_version: str
    artifacts: tuple[BackendArtifact, ...]


@dataclass(frozen=True)
class ProductionBackend:
    module: ModuleType
    bank: object
    provenance: BackendProvenance


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def validate_production_backend(
    manifest_path=DEFAULT_MANIFEST, *, native: bool = True,
) -> BackendProvenance:
    """Validate the package manifest without importing or executing the solver."""
    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.is_file():
        raise BackendManifestError(f"algebraic backend manifest is missing: {manifest_path}")
    raw = manifest_path.read_bytes()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BackendManifestError(f"invalid algebraic backend manifest: {manifest_path}") from error
    if manifest.get("schema_version") != 1:
        raise BackendManifestError("unsupported algebraic backend manifest schema")
    relative_root = manifest.get("package_root_from_manifest")
    if not isinstance(relative_root, str):
        raise BackendManifestError("backend manifest does not define its package root")
    root = (manifest_path.parent / relative_root).resolve()
    runtime = manifest.get("runtime", {})
    actual_versions = {"numpy": np.__version__, "scipy": scipy.__version__}
    for package, actual in actual_versions.items():
        expected = runtime.get(package)
        if expected != actual:
            raise BackendManifestError(
                f"frozen algebraic backend requires {package}=={expected}, found {actual}")
    records = []
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise BackendManifestError("backend manifest contains no artifacts")
    offline_artifacts = manifest.get("offline_artifacts", [])
    if not isinstance(offline_artifacts, list):
        raise BackendManifestError("backend manifest offline_artifacts must be a list")
    seen = set()
    for entries, runtime_artifact in ((artifacts, True), (offline_artifacts, False)):
        for entry in entries:
            relative = entry.get("path")
            if not isinstance(relative, str) or relative in seen:
                raise BackendManifestError(
                    f"invalid or duplicate backend artifact path: {relative!r}")
            seen.add(relative)
            role = str(entry.get("role", ""))
            if not native and role.startswith("native_"):
                continue
            candidate = (root / relative).resolve()
            if not _inside(root, candidate):
                raise BackendManifestError(f"backend artifact escapes package root: {relative}")
            if not candidate.is_file():
                raise BackendManifestError(f"algebraic backend resource is missing: {candidate}")
            expected_size = entry.get("bytes")
            actual_size = candidate.stat().st_size
            if expected_size != actual_size:
                raise BackendManifestError(
                    f"algebraic backend resource size mismatch: {relative}; "
                    f"expected {expected_size}, found {actual_size}")
            actual_hash = hashlib.sha256(candidate.read_bytes()).hexdigest()
            expected_hash = entry.get("sha256")
            if expected_hash != actual_hash:
                raise BackendManifestError(
                    f"algebraic backend resource SHA-256 mismatch: {relative}; "
                    f"expected {expected_hash}, found {actual_hash}")
            if runtime_artifact:
                records.append(BackendArtifact(relative, actual_size, actual_hash, role))
    return BackendProvenance(
        backend_id=str(manifest.get("backend_id", "")),
        bridge_status=str(manifest.get("bridge_status", "")),
        manifest_path=str(manifest_path),
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        repository_root=str(root),
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
        artifacts=tuple(records),
    )


def _verified_relative_module(name: str, expected: Path) -> ModuleType:
    module = importlib.import_module(name, package=__package__)
    actual = Path(module.__file__).resolve() if module.__file__ else None
    if actual != expected.resolve():
        raise BackendManifestError(
            f"algebraic backend module collision for {name}: expected {expected}, found {actual}")
    return module


@lru_cache(maxsize=4)
def _load(manifest_path: str, native: bool) -> ProductionBackend:
    provenance = validate_production_backend(manifest_path, native=native)
    root = Path(provenance.repository_root)
    try:
        module = _verified_relative_module(".projective_template", root / "projective_template.py")
        _verified_relative_module(".fixed_template", root / "fixed_template.py")
        _verified_relative_module(".action_types", root / "action_types.py")
        bank = module.ProjectiveTemplateBank()
        if native:
            native_module = _verified_relative_module(
                ".native.cube_polish", root / "native" / "cube_polish.py")
            native_module.load_kernel()
    except (ImportError, OSError, ValueError, FileNotFoundError) as error:
        raise BackendManifestError(f"cannot preload packaged algebraic backend: {error}") from error
    return ProductionBackend(module=module, bank=bank, provenance=provenance)


def load_production_backend(
    *, native: bool = True, manifest_path=DEFAULT_MANIFEST,
) -> ProductionBackend:
    """Validate, import, preload, and cache the packaged fixed backend."""
    return _load(str(Path(manifest_path).resolve()), bool(native))


__all__ = [
    "BackendManifestError",
    "BackendProvenance",
    "DEFAULT_MANIFEST",
    "ProductionBackend",
    "load_production_backend",
    "validate_production_backend",
]
