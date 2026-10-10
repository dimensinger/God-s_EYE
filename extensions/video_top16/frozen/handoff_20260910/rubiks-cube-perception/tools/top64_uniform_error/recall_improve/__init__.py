"""GTR-R1 recall-improvement package.

Holds the thin observation layer (``lineage``) and, from R2 onward, the unified
objective and experiment drivers.  Importing this package must never change
solver behaviour.
"""
from .lineage import LineageWriter, input_fingerprint, item_summary, stable_id

__all__ = ["LineageWriter", "input_fingerprint", "item_summary", "stable_id"]
