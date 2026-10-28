"""对冻结研究全根器的校验式过渡加载器。

这是迁入 ``core/pose/algebra`` 前的临时桥。研究目录中的每个运行时文件均由清单
固定大小和 SHA-256；加载发生一次，模板库和可选 DLL 同时预热。清单不匹配时
显式失败，绝不退回动态 Macaulay、QR 或 RREF 路径。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import scipy


DEFAULT_MANIFEST = Path(__file__).with_name("research_backend_manifest.json")


class BackendManifestError(RuntimeError):
    """冻结后端缺失、被修改或运行环境不匹配。"""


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
class ResearchBackend:
    module: ModuleType
    bank: object
    provenance: BackendProvenance


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def validate_research_backend(manifest_path=DEFAULT_MANIFEST, *, native: bool = True) -> BackendProvenance:
    """逐项校验清单、版本、大小与哈希，不导入或执行求根器。

    纯 Python 路径不要求当前平台的 DLL 或其构建材料存在；它仍校验两个固定
    模板库及全部 Python 求根依赖。
    """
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
    relative_root = manifest.get("repository_root_from_manifest")
    if not isinstance(relative_root, str):
        raise BackendManifestError("backend manifest does not define its repository root")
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
    seen = set()
    for entry in artifacts:
        relative = entry.get("path")
        if not isinstance(relative, str) or relative in seen:
            raise BackendManifestError(f"invalid or duplicate backend artifact path: {relative!r}")
        seen.add(relative)
        role = str(entry.get("role", ""))
        if not native and role.startswith("native_"):
            continue
        candidate = (root / relative).resolve()
        if not _inside(root, candidate):
            raise BackendManifestError(f"backend artifact escapes repository root: {relative}")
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


def _verified_module(name: str, expected: Path) -> ModuleType:
    module = importlib.import_module(name)
    actual = Path(module.__file__).resolve() if module.__file__ else None
    if actual != expected.resolve():
        raise BackendManifestError(
            f"algebraic backend module collision for {name}: expected {expected}, found {actual}")
    return module


@lru_cache(maxsize=4)
def _load(manifest_path: str, native: bool) -> ResearchBackend:
    provenance = validate_research_backend(manifest_path, native=native)
    root = Path(provenance.repository_root)
    research_directory = root / "test" / "positionSolve"
    inserted = str(research_directory) not in sys.path
    if inserted:
        sys.path.insert(0, str(research_directory))
    try:
        module = _verified_module(
            "cube_2x2_projective_template", research_directory / "cube_2x2_projective_template.py")
        # 这些裸模块名是当前研究实现自身的依赖；逐个核对可阻止同名模块劫持。
        _verified_module("cube_2x2_fixed_template", research_directory / "cube_2x2_fixed_template.py")
        _verified_module("cube_2x2_action_matrix", research_directory / "cube_2x2_action_matrix.py")
        _verified_module("cube_pnp_polynomial", research_directory / "cube_pnp_polynomial.py")
        bank = module.ProjectiveTemplateBank()
        if native:
            native_module = _verified_module(
                "native.cube_polish", research_directory / "native" / "cube_polish.py")
            native_module.load_kernel()
    except (ImportError, OSError, ValueError, FileNotFoundError) as error:
        raise BackendManifestError(f"cannot preload frozen algebraic backend: {error}") from error
    finally:
        if inserted:
            try:
                sys.path.remove(str(research_directory))
            except ValueError:
                pass
    return ResearchBackend(module=module, bank=bank, provenance=provenance)


def load_research_backend(*, native: bool = True, manifest_path=DEFAULT_MANIFEST) -> ResearchBackend:
    """校验并缓存加载研究后端；``native=True`` 同时验证并预载 DLL。"""
    return _load(str(Path(manifest_path).resolve()), bool(native))
