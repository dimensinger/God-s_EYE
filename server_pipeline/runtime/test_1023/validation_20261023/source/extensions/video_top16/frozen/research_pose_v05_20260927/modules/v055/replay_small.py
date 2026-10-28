"""A few individual starts, with no retrieval or fixed-set quality run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from modules.v055.optimizer import refine_one_analytic
from tools.pose_speedup_v05.baseline import BASE, CONFIG, DATA, read_json, read_jsonl
from tools.pose_speedup_v041.refine import input_points, refine_one


def main():
    observations = read_jsonl(DATA / "observations.jsonl")
    cfg = read_json(CONFIG)
    result = []
    for frame, parent in ((17, 0), (17, 4), (465, 0)):
        row = read_json(BASE / "pose/B" / f"{frame:04d}.json")
        q = np.asarray(row["starts"][parent], float)
        data, _ = input_points(observations[frame])
        old_q, old = refine_one(q, data, cfg)
        new_q, new = refine_one_analytic(q, data, cfg)
        result.append(dict(frame=frame, parent=parent,
                           old_reason=old["reason"], new_reason=new["reason"],
                           old_score=old.get("score"), new_score=new.get("score"),
                           old_residual_calls=old["residual_calls"],
                           new_residual_calls=new["residual_calls"],
                           new_jacobian_calls=new["jacobian_calls"],
                           boundary_probe_calls=new.get("probe_calls", 0),
                           boundary_fallbacks=new.get("boundary_fallbacks", 0),
                           max_parameter_change=float(np.max(np.abs(old_q-new_q)))
                           if old_q is not None and new_q is not None else None))
    output = Path(__file__).with_name("replay_small.json")
    output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
