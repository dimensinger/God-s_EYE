"""Offline 500-frame quality comparison for the isolated compiled component."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
for folder in (WORK, ROOT / "handoff_20260910/rubiks-cube-perception",
               ROOT / "research_pose_v041_20260927",
               ROOT / "research_pose_v05_20260927"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from pose_v06.reference import Reference
from pose_v06.native_solver import adjust
from tools.pose_speedup_v05.baseline import fixed_100, read_jsonl
from tools.pose_speedup_v041.full500 import judge_until_hit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("fixed100", "full500"), required=True)
    args = parser.parse_args()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2
    cv2.setNumThreads(1)
    resources = json.loads((WORK / "configs/reference.json").read_text(encoding="utf-8"))
    ref = Reference(resources["reference_final_config"])
    old_rows = read_jsonl(Path(resources["reference_results"]))
    truths = read_jsonl(Path(resources["dataset"]) / "hidden_gt.jsonl")
    if not (len(old_rows) == len(truths) == len(ref.observations) == 500):
        raise ValueError("The frozen frame counts disagree")
    out = WORK / "artifacts/062"
    rows_dir = out / "quality500_rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    current, starts, _ = ref.select(ref.observations[17])
    adjust(current, starts, ref.pipeline.pose_cfg,
           batch_settings=ref.pipeline.batch_cfg, compile_jacobian=True)
    started = time.perf_counter()
    indices = tuple(fixed_100()) if args.mode == "fixed100" else tuple(range(500))
    preexisting_rows = sum((rows_dir / f"{i:04d}.json").exists() for i in indices)
    for count, i in enumerate(indices, 1):
        path = rows_dir / f"{i:04d}.json"
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if row["frame_index"] != i or row["frame_key"] != ref.observations[i]["frame_key"]:
                raise ValueError(f"Old or mismatched result: {path}")
        else:
            current, starts, selection = ref.select(ref.observations[i])
            prediction = adjust(current, starts, ref.pipeline.pose_cfg,
                                batch_settings=ref.pipeline.batch_cfg,
                                compile_jacobian=True)
            judgment = judge_until_hit(prediction, truths[i])
            row = dict(frame_index=i, frame_key=ref.observations[i]["frame_key"],
                       input_contract="R1", starts=len(starts),
                       selection_template_ids=selection.get("template_ids"),
                       prediction=prediction, judgment=judgment)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(row, ensure_ascii=False, allow_nan=False),
                            encoding="utf-8")
            temp.replace(path)
        if count % 25 == 0 or count == len(indices):
            print(f"{args.mode} {count}/{len(indices)} elapsed {time.perf_counter()-started:.1f}s", flush=True)
    paired = []
    frame_keys = []
    for i in indices:
        old = old_rows[i]
        new = json.loads((rows_dir / f"{i:04d}.json").read_text(encoding="utf-8"))
        frame_keys.append(new["frame_key"])
        paired.append((bool(old["judgment"]["top16"]),
                       bool(new["judgment"]["top16"])))
    if len(set(frame_keys)) != len(indices):
        raise ValueError("Duplicate frame_key in completed quality subset")
    gained = [i for i, (old, new) in zip(indices, paired) if new and not old]
    lost = [i for i, (old, new) in zip(indices, paired) if old and not new]
    summary = dict(n=len(indices), old_top16=sum(old for old, _ in paired),
                   new_top16=sum(new for _, new in paired), gained=gained, lost=lost,
                   status="quality_completed_component_only")
    filename = "quality100.json" if args.mode == "fixed100" else "quality500.json"
    (out / filename).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = dict(mode=args.mode, expected=len(indices), completed=len(indices),
                    unique_frame_keys=len(set(frame_keys)),
                    reused_existing_rows=preexisting_rows,
                    rows_directory=str(rows_dir),
                    directory_contains_sparse_results_until_full500=True)
    (out / f"manifest_{args.mode}.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
