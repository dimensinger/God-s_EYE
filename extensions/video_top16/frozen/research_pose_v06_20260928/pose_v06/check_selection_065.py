"""Small exact-query audit for the experimental compiled coarse lookup."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

G = Path("D:/Projects/other/GodsEye")
for path in (
    G / "research_pose_v06_20260928",
    G / "research_pose_v05_20260927",
    G / "research_pose_v0421_20260927",
    G / "research_pose_v042_20260927",
    G / "research_pose_v041_20260927",
    G / "handoff_20260910/rubiks-cube-perception",
):
    if str(path) not in sys.path:
        sys.path.append(str(path))

from tools.pose_speedup_v05.baseline import (
    DATA, LIBRARY, fixed_100, prepare_legacy_config, read_jsonl,
)

prepare_legacy_config()

import numpy as np
from tools.pose_speedup_v041.geometry import anchors, normalize_rays
from tools.pose_speedup_v041.refine import input_points
from tools.pose_speedup_v05.lookup_v053 import ReverseLookupIndex
from pose_v06.selection_065 import CompiledLookupIndex, FusedLookupIndex


class BaselineQueryView:
    def __init__(self, index):
        self.index = index

    def __getattr__(self, name):
        return getattr(self.index, name)

    def query(self, *args, **kwargs):
        return ReverseLookupIndex.query(self.index, *args, **kwargs)


def main():
    observations = read_jsonl(DATA / "observations.jsonl")
    index_type = FusedLookupIndex if "--fused" in sys.argv else CompiledLookupIndex
    index = index_type(LIBRARY)
    whole = "--full-selection" in sys.argv
    if whole:
        from modules.v057.composition import SelectionOptions, select_composed
        from tools.pose_speedup_v05.baseline import Context
        options = SelectionOptions(lookup=True, geometry_cache=True,
                                   lazy_assignment=True)
        context = Context()
        baseline_index = BaselineQueryView(index)
    checked = 0
    max_score_delta = 0.0
    frames = range(len(observations)) if "--all" in sys.argv else fixed_100()
    for frame in frames:
        from tools.pose_speedup_v05.baseline import canonical_reference_input
        o = canonical_reference_input(observations[frame])
        data, status = input_points(o)
        if status in ("NO_ROI", "UNSUPPORTED_ROI_COUNT", "INVALID_ROI",
                      "NO_OBSERVATIONS"):
            continue
        if whole:
            original_starts, original_selection = select_composed(
                o, context, options, index=baseline_index)
            new_starts, new_selection = select_composed(
                o, context, options, index=index)
            if original_selection["template_ids"] != new_selection["template_ids"]:
                raise AssertionError(f"frame {frame}: selected ids differ")
            if not np.array_equal(np.asarray(original_starts),
                                  np.asarray(new_starts)):
                raise AssertionError(f"frame {frame}: start parameters differ")
        anchor = anchors(o["observed_rois"][0]["roi"])[0]
        normalized = normalize_rays(data["xy"], anchor, data["K"])
        fx = data["K"][0, 0]
        original, _ = ReverseLookupIndex.query(
            index, normalized, data["kind"], fx)
        compiled, _ = CompiledLookupIndex.query(
            index, normalized, data["kind"], fx)
        if [x[1] for x in original] != [x[1] for x in compiled]:
            raise AssertionError(f"frame {frame}: pool ids or order changed")
        delta = max((abs(x[0] - y[0]) for x, y in zip(original, compiled)),
                    default=0.0)
        max_score_delta = max(delta, max_score_delta)
        if delta > 1e-9:
            raise AssertionError(f"frame {frame}: score difference {delta}")
        checked += 1
    print(dict(checked=checked, max_score_delta=max_score_delta,
               expected_frames=len(frames), full_selection=whole,
               index_type=index_type.__name__))


if __name__ == "__main__":
    main()
