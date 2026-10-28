"""Small-frame candidate-equivalence check; no optimization or GT judge."""
from __future__ import annotations

import argparse
import json

import numpy as np

from tools.pose_speedup_v05.baseline import BASE, Context, DATA, read_json, read_jsonl
from .composition import SelectionOptions, select_composed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    parser.add_argument("--lookup", action="store_true")
    args = parser.parse_args()
    observations = read_jsonl(DATA / "observations.jsonl")
    context = Context()
    index = None
    if args.lookup:
        from tools.pose_speedup_v05.lookup_v053 import ReverseLookupIndex
        index = ReverseLookupIndex(context.library)
    for frame in args.frames:
        if frame not in range(500):
            raise ValueError(frame)
        starts, selection = select_composed(
            observations[frame], context,
            SelectionOptions(lookup=args.lookup, geometry_cache=True, lazy_assignment=True),
            index=index)
        reference = read_json(BASE / "pose/B" / f"{frame:04d}.json")
        ids_equal = selection["template_ids"] == reference["selection"]["template_ids"]
        left = np.asarray(starts).reshape(-1, 8)
        right = np.asarray(reference["starts"]).reshape(-1, 8)
        equal = ids_equal and left.shape == right.shape and np.array_equal(left, right)
        print(json.dumps(dict(frame_index=frame, ids_equal=ids_equal,
                              starts_equal=bool(equal), count=len(starts))))
        if not equal:
            raise AssertionError(f"Frame {frame} changed selection")


if __name__ == "__main__":
    main()
