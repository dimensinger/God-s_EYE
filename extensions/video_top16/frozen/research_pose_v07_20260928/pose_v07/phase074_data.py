"""Read-only teacher audit and reproducible v0.7.4 feature preparation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pose_v07.common import V6, WORK
from pose_v07.common import val200_indices
from pose_v07.phase074_model import branch_context, feature_contract


SOURCE = V6 / "artifacts/067/teacher"
INPUT = V6 / "inputs/067"
OUTPUT = WORK / "artifacts/074/features_I"
SPLIT_CHUNKS = {"train": 20, "validation": 2}
SPLIT_FRAMES = {"train": 10_000, "validation": 1_000}
SPLIT_PAIRS = {"train": 159_984, "validation": 16_000}


def _rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def validation200_ids() -> frozenset[int]:
    """The only validation frame identifiers allowed in phase 074."""
    ids = frozenset(val200_indices())
    if len(ids) != 200 or min(ids) < 0 or max(ids) >= 1000:
        raise RuntimeError("Invalid frozen VAL200 manifest")
    return ids


def read_compact(split: str, chunk: int, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Read compact teacher pairs, filtering validation before concatenation."""
    if split not in SPLIT_CHUNKS or not 0 <= chunk < SPLIT_CHUNKS[split]:
        raise ValueError((split, chunk))
    source = SOURCE / split / f"chunk_{chunk:03d}.npz"
    with np.load(source, allow_pickle=False) as old:
        if split == "validation":
            keep = np.isin(old["frame_id"], list(validation200_ids()))
            selected = set(int(x) for x in old["frame_id"][keep])
            expected = {x for x in validation200_ids() if x // 500 == chunk}
            if selected != expected or int(keep.sum()) != 16 * len(expected):
                raise RuntimeError(f"Incomplete VAL200 candidate rows: {source}")
        else:
            keep = slice(None)
        arrays = {key: old[key][keep].copy() for key in names}
    return arrays


def audit_sources() -> dict:
    """Check split counts, row identity and compact feature dimensions."""
    report = {"feature_contract": feature_contract(), "splits": {}}
    train_seeds: set[int] = set()
    for split, n_chunks in SPLIT_CHUNKS.items():
        if split == "validation":
            ids = validation200_ids()
            total_pairs = 0
            for chunk in range(n_chunks):
                arrays = read_compact(split, chunk, ("frame_id", "context", "target"))
                frame_ids = arrays["frame_id"]
                expected = {index for index in ids if index // 500 == chunk}
                if set(map(int, frame_ids)) != expected:
                    raise RuntimeError(f"Validation manifest mismatch: chunk {chunk}")
                if arrays["context"].shape != (len(frame_ids), 13) or arrays["target"].shape != (len(frame_ids), 8):
                    raise RuntimeError(f"Validation feature shape mismatch: chunk {chunk}")
                total_pairs += len(frame_ids)
                for frame in expected:
                    row = json.loads((SOURCE / split / "rows" / f"{frame:05d}.json").read_text(encoding="utf-8"))
                    if row["frame_key"] != f"v067_validation:{frame:05d}":
                        raise RuntimeError(f"Validation frame key mismatch: {frame}")
            if total_pairs != 16 * len(ids):
                raise RuntimeError("Incomplete VAL200 teacher pairs")
            report["splits"][split] = {"frames": len(ids), "pairs": total_pairs,
                                         "source": "frozen_VAL200_only"}
            continue
        stats_path = SOURCE / split / "statistics.json"
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        if (not stats["all_chunks_complete"] or
                stats["completed_frames"] != SPLIT_FRAMES[split] or
                stats["totals"]["valid_pairs"] != SPLIT_PAIRS[split]):
            raise RuntimeError(f"Incomplete teacher set: {split}")
        row_files = sorted((SOURCE / split / "rows").glob("*.json"))
        if len(row_files) != SPLIT_FRAMES[split]:
            raise RuntimeError(f"Wrong teacher row count: {split}")
        pair_count = 0
        seeds = train_seeds
        for chunk in range(n_chunks):
            compact = SOURCE / split / f"chunk_{chunk:03d}.npz"
            obs_path = INPUT / split / f"chunk_{chunk:03d}/observations.jsonl"
            gt_path = INPUT / split / f"chunk_{chunk:03d}/hidden_gt.jsonl"
            observations = list(_rows(obs_path))
            gts = list(_rows(gt_path))
            if len(observations) != 500 or len(gts) != 500:
                raise RuntimeError(f"Wrong input row count: {split}/{chunk}")
            if any(a["frame_key"] != b["frame_key"] for a, b in zip(observations, gts)):
                raise RuntimeError(f"Observation/GT key mismatch: {split}/{chunk}")
            seeds.update(int(row["scene"]["seed"]) for row in gts)
            with np.load(compact, allow_pickle=False) as data:
                n = len(data["target"])
                if any(len(data[key]) != n for key in (
                        "observed", "observed_mask", "projected", "projected_mask",
                        "context", "improved", "frame_id", "parent_id")):
                    raise RuntimeError(f"Compact pair length mismatch: {compact}")
                if data["context"].shape != (n, 13) or data["target"].shape != (n, 8):
                    raise RuntimeError(f"Compact shape mismatch: {compact}")
                if not np.isfinite(data["context"]).all() or not np.isfinite(data["target"]).all():
                    raise RuntimeError(f"Nonfinite compact features: {compact}")
                frame_ids = data["frame_id"]
                if np.any(frame_ids < chunk * 500) or np.any(frame_ids >= (chunk + 1) * 500):
                    raise RuntimeError(f"Compact frame index mismatch: {compact}")
                pair_count += n
            for local, row in enumerate(observations):
                index = chunk * 500 + local
                teacher = json.loads(row_files[index].read_text(encoding="utf-8"))
                if row["frame_key"] != teacher["frame_key"]:
                    raise RuntimeError(f"Teacher frame key mismatch: {split}/{index}")
        if pair_count != SPLIT_PAIRS[split] or len(seeds) != SPLIT_FRAMES[split]:
            raise RuntimeError(f"Pair/geometry count mismatch: {split}")
        report["splits"][split] = {"frames": len(row_files), "pairs": pair_count,
                                    "unique_geometry_seeds": len(seeds)}
    report["train_validation_seed_overlap"] = "inherited_from_v0.6.7_source_audit"
    return report


def encode_chunk_I(split: str, chunk: int) -> dict:
    """Append candidate orientation/direction to existing 13-D features."""
    if split not in SPLIT_CHUNKS or not 0 <= chunk < SPLIT_CHUNKS[split]:
        raise ValueError((split, chunk))
    source = SOURCE / split / f"chunk_{chunk:03d}.npz"
    with np.load(source, allow_pickle=False) as old:
        names = tuple(old.files)
    arrays = read_compact(split, chunk, names)
    context = arrays["context"]
    if context.shape != (len(arrays["target"]), 13):
        raise RuntimeError("Source context dimension changed")
    extras = np.empty((len(context), 9), dtype=np.float32)
    row_cache: dict[int, dict] = {}
    for i, (frame, parent) in enumerate(zip(arrays["frame_id"], arrays["parent_id"])):
        frame = int(frame)
        if frame not in row_cache:
            row_cache[frame] = json.loads((SOURCE / split / "rows" /
                                          f"{frame:05d}.json").read_text(encoding="utf-8"))
        states = row_cache[frame]["teacher_states"]
        state = next((item for item in states if int(item["parent_index"]) == int(parent)), None)
        if state is None:
            raise RuntimeError(f"Missing teacher candidate: {split}/{frame}/{parent}")
        extras[i] = branch_context(np.asarray(state["start"], dtype=np.float64))
    arrays["context"] = np.column_stack((context, extras)).astype(np.float32)
    if arrays["context"].shape != (len(context), 22) or not np.isfinite(arrays["context"]).all():
        raise RuntimeError("Invalid encoded context")
    folder = OUTPUT / split
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / source.name
    temporary = destination.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(destination)
    return {"split": split, "chunk": chunk, "pairs": len(context),
            "source": str(source), "output": str(destination)}


def load_tensor_split(split: str, variant: str):
    """Load all train pairs or strictly the 200 selected validation frames."""
    import torch

    if split not in SPLIT_CHUNKS or variant not in ("I", "P"):
        raise ValueError((split, variant))
    names = ("observed", "observed_mask", "projected", "projected_mask",
             "context", "target", "improved")
    arrays = {name: [] for name in names}
    for chunk in range(SPLIT_CHUNKS[split]):
        if variant == "I":
            file = OUTPUT / split / f"chunk_{chunk:03d}.npz"
            if not file.is_file():
                raise FileNotFoundError(f"Encode I features first: {file}")
            with np.load(file, allow_pickle=False) as compact:
                data = {name: compact[name].copy() for name in names}
                frame_ids = compact["frame_id"].copy()
            if split == "validation" and not set(map(int, frame_ids)) <= validation200_ids():
                raise RuntimeError("Encoded I validation includes frames outside VAL200")
        else:
            data = read_compact(split, chunk, names)
        for name in names:
            arrays[name].append(data[name])
    result = tuple(torch.from_numpy(np.concatenate(arrays[name], axis=0))
                   for name in names)
    expected = 159_984 if split == "train" else 3_200
    if len(result[0]) != expected or any(len(item) != expected for item in result):
        raise RuntimeError(f"Wrong {variant}/{split} pair count: {len(result[0])}")
    return result
