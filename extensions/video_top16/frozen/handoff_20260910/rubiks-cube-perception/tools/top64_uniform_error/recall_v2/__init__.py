"""Geometry-recall remediation (GTR-v1) — P0 baseline freeze and later milestones.

This package is additive: it does not import or modify the legacy
``tools.top64_uniform_error`` entry points.  New code lives here so the old
solver, configs and artifacts stay byte-identical for regression.
"""

SCHEMA_VERSION = "top64-geometry-recall-v2"
