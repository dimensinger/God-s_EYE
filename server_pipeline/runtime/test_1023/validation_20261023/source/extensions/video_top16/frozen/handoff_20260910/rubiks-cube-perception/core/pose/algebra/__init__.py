"""固定全根器的生产加载边界与显式研究对照桥。"""

from .production_loader import (
    BackendManifestError,
    BackendProvenance,
    load_production_backend,
    validate_production_backend,
)
from .research_bridge import (
    BackendManifestError as ResearchBackendManifestError,
    load_research_backend,
    validate_research_backend,
)

__all__ = [
    "BackendManifestError",
    "BackendProvenance",
    "ResearchBackendManifestError",
    "load_production_backend",
    "load_research_backend",
    "validate_production_backend",
    "validate_research_backend",
]
