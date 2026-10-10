"""Generate per-start local teacher labels without exposing GT to the solver."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .composition_066 import Pipeline
from .dataset_067 import (CHUNK_SIZE, DECISION, OUT as INPUT, SPLITS, WORK,
                          allowed_to_generate, write_json)
from .model_067 import CorrectionLimits, encode_candidate

from tools.pose_speedup_v041.geometry import project, visible
from tools.pose_speedup_v041.refine import input_points
from tools.pose_speedup_v05.baseline import canonical_reference_input


FINAL_CONFIG = WORK / "artifacts" / "066" / "final_config.json"
OUT = WORK / "artifacts" / "067"
LIMITS = CorrectionLimits()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def target(start: np.ndarray, refined: np.ndarray) -> tuple[np.ndarray, bool]:
    turn = (Rotation.from_rotvec(refined[:3]) *
            Rotation.from_rotvec(start[:3]).inv()).as_rotvec()
    angle = (refined[6:8] - start[6:8] + np.pi) % (2 * np.pi) - np.pi
    raw = np.r_[turn / np.deg2rad(LIMITS.rotation_degrees),
                (refined[3:6] - start[3:6]) /
                (3 * LIMITS.translation_cube_sides),
                angle / np.deg2rad(LIMITS.layer_degrees)]
    clipped = bool(np.any(np.abs(raw) > 1.))
    return np.clip(raw, -1., 1.).astype(np.float32), clipped


def frame_row(pipe: Pipeline, observation: dict) -> dict:
    selection, states = pipe.offline_teacher_states(observation)
    return {"frame_key": observation["frame_key"],
            "template_ids": selection.get("template_ids", []),
            "teacher_states": states}


def compact_chunk(split: str, chunk: int, observations: list[dict],
                  teacher_dir: Path) -> dict:
    observed, observed_mask, projected, projected_mask = [], [], [], []
    contexts, labels, improved, frame_ids, parent_ids = [], [], [], [], []
    stats = {"frames": len(observations), "teacher_starts": 0,
             "valid_pairs": 0, "improved_pairs": 0, "unchanged_pairs": 0,
             "invalid_parents": 0, "feature_errors": 0, "clipped_targets": 0,
             "zero_observation_frames": 0}
    for local, observation in enumerate(observations):
        global_id = chunk * CHUNK_SIZE + local
        row = json.loads((teacher_dir / f"{global_id:05d}.json").read_text(encoding="utf-8"))
        if row["frame_key"] != observation["frame_key"]:
            raise RuntimeError(f"Stale teacher state at frame {global_id}")
        data, state = input_points(canonical_reference_input(observation))
        if state == "NO_OBSERVATIONS":
            stats["zero_observation_frames"] += 1
        states = row["teacher_states"]
        stats["teacher_starts"] += len(states)
        for item in states:
            if not item["valid_parent"] or data is None or not len(data["xy"]):
                stats["invalid_parents"] += 1
                continue
            q = np.asarray(item["start"], dtype=np.float64)
            refined = np.asarray(item["refined"], dtype=np.float64)
            try:
                uv, _ = project(q, data["K"])
                mask = visible(q, data["K"], data["image"])
                a, am, b, bm, ctx = encode_candidate(data, q, uv, mask)
            except (ValueError, FloatingPointError, OverflowError):
                stats["feature_errors"] += 1
                continue
            report = item["report"]
            old_score = float(report.get("initial", float("inf")))
            new_score = float(report.get("score", float("inf")))
            is_improved = bool(report.get("support", 0) > 0 and
                               np.isfinite(old_score) and np.isfinite(new_score) and
                               new_score < old_score - 1e-10)
            if is_improved:
                y, clipped = target(q, refined)
                stats["clipped_targets"] += int(clipped)
                stats["improved_pairs"] += 1
            else:
                y = np.zeros(8, dtype=np.float32)
                stats["unchanged_pairs"] += 1
            observed.append(a); observed_mask.append(am)
            projected.append(b); projected_mask.append(bm)
            contexts.append(ctx); labels.append(y)
            improved.append(is_improved)
            frame_ids.append(global_id)
            parent_ids.append(int(item["parent_index"]))
            stats["valid_pairs"] += 1
    arrays = dict(observed=np.asarray(observed, dtype=np.float32),
                  observed_mask=np.asarray(observed_mask, dtype=bool),
                  projected=np.asarray(projected, dtype=np.float32),
                  projected_mask=np.asarray(projected_mask, dtype=bool),
                  context=np.asarray(contexts, dtype=np.float32),
                  target=np.asarray(labels, dtype=np.float32),
                  improved=np.asarray(improved, dtype=bool),
                  frame_id=np.asarray(frame_ids, dtype=np.int32),
                  parent_id=np.asarray(parent_ids, dtype=np.int16))
    if not stats["valid_pairs"]:
        raise RuntimeError(f"No usable teacher pairs: {split} chunk {chunk}")
    output = OUT / "teacher" / split / f"chunk_{chunk:03d}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(output)
    write_json(output.with_suffix(".json"), stats)
    return stats


def run(split: str, chunk_start: int = 0, chunk_stop: int | None = None,
        recompact_only: bool = False) -> None:
    allowed_to_generate()
    frozen = json.loads(FINAL_CONFIG.read_text(encoding="utf-8"))
    if frozen.get("status") != "frozen_after_500_quality_60_coordinate_3x500_timing":
        raise RuntimeError("v0.6.6 configuration is not frozen")
    pipe = None if recompact_only else Pipeline.from_final_config(FINAL_CONFIG)
    count = int(SPLITS[split]["count"])
    number_of_chunks = (count + CHUNK_SIZE - 1) // CHUNK_SIZE
    if chunk_stop is None:
        chunk_stop = number_of_chunks
    if not 0 <= chunk_start < chunk_stop <= number_of_chunks:
        raise ValueError("Invalid chunk interval")
    teacher_dir = OUT / "teacher" / split / "rows"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    for chunk in range(chunk_start, chunk_stop):
        folder = INPUT / split / f"chunk_{chunk:03d}"
        observations = read_jsonl(folder / "observations.jsonl")
        if len(observations) != min(CHUNK_SIZE, count - chunk * CHUNK_SIZE):
            raise RuntimeError(f"Incomplete input chunk: {folder}")
        for local, observation in enumerate(observations):
            index = chunk * CHUNK_SIZE + local
            path = teacher_dir / f"{index:05d}.json"
            if path.exists():
                old = json.loads(path.read_text(encoding="utf-8"))
                if old["frame_key"] != observation["frame_key"]:
                    raise RuntimeError(f"Stale teacher row: {path}")
            else:
                if recompact_only:
                    raise RuntimeError(f"Missing teacher state for re-encoding: {path}")
                write_json(path, frame_row(pipe, observation))
            if (local + 1) % 25 == 0:
                print(f"teacher {split}: {index+1}/{count}", flush=True)
        compact_chunk(split, chunk, observations, teacher_dir)
        stat_files = sorted((OUT / "teacher" / split).glob("chunk_*.json"))
        totals = [json.loads(path.read_text(encoding="utf-8")) for path in stat_files]
        write_json(OUT / "teacher" / split / "statistics.json",
                   {"split": split, "completed_chunks": len(totals),
                    "completed_frames": sum(r["frames"] for r in totals),
                    "all_chunks_complete": len(totals) == number_of_chunks,
                    "totals": {key: sum(r[key] for r in totals)
                               for key in totals[0]}})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=tuple(SPLITS))
    parser.add_argument("--chunk-start", type=int, default=0)
    parser.add_argument("--chunk-stop", type=int)
    parser.add_argument("--recompact-only", action="store_true")
    args = parser.parse_args()
    run(args.split, args.chunk_start, args.chunk_stop, args.recompact_only)


if __name__ == "__main__":
    main()
