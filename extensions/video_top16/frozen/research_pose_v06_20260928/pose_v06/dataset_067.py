"""Prepare disjoint geometry splits for the optional v0.6.7 experiment.

The default command only checks the planned seeds and available resources.
Generation requires both --generate and a positive decision from v0.6.6.
The original geometry/error generator remains read-only.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parent
REPO = ROOT / "handoff_20260910" / "rubiks-cube-perception"
V041 = ROOT / "research_pose_v041_20260927"
DATA = V041 / "inputs" / "size_trial500_d5_20_57mm_f1920"
DECISION = WORK / "artifacts" / "066" / "decision_067.json"
OUT = WORK / "inputs" / "067"
SPLITS = {
    "train": {"count": 10000, "master_seed": 2026092871,
              "geometry_seed_first": 2600000000},
    "validation": {"count": 1000, "master_seed": 2026092872,
                   "geometry_seed_first": 2700000000},
}
INDEPENDENT_GEOMETRY_SEED_FIRST = 2800000000
INDEPENDENT_COUNT = 500
CHUNK_SIZE = 500


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_development_seeds() -> set[int]:
    path = DATA / "hidden_gt.jsonl"
    values: set[int] = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                values.add(int(json.loads(line)["scene"]["seed"]))
    if len(values) != 500:
        raise RuntimeError(f"Development set has {len(values)} unique scene seeds, expected 500")
    return values


def planned_seeds(split: str) -> range:
    if split not in SPLITS:
        raise ValueError(split)
    spec = SPLITS[split]
    start = int(spec["geometry_seed_first"])
    return range(start, start + int(spec["count"]))


def verify_disjoint() -> dict:
    dev = read_development_seeds()
    train = set(planned_seeds("train"))
    validation = set(planned_seeds("validation"))
    independent = set(range(INDEPENDENT_GEOMETRY_SEED_FIRST,
                            INDEPENDENT_GEOMETRY_SEED_FIRST + INDEPENDENT_COUNT))
    groups = {"development": dev, "train": train,
              "validation": validation, "independent_reserved": independent}
    names = list(groups)
    overlaps = {f"{a}__{b}": len(groups[a] & groups[b])
                for i, a in enumerate(names) for b in names[i + 1:]}
    if any(overlaps.values()):
        raise RuntimeError(f"Geometry seed split overlap: {overlaps}")
    return {"counts": {key: len(value) for key, value in groups.items()},
            "overlaps": overlaps,
            "ranges": {key: [min(value), max(value)] for key, value in groups.items()}}


def resources() -> dict:
    disk = shutil.disk_usage(WORK)
    return {"free_disk_bytes": disk.free,
            "free_disk_gb": round(disk.free / 1e9, 1),
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
            "source_dataset_exists": DATA.is_dir(),
            "reference_error_bank_exists": (
                REPO / "artifacts" / "pose_joint_error_v1" /
                "20260922_run001" / "p1" / "frame_error_bank.jsonl").is_file()}


def plan() -> dict:
    return {"splits": SPLITS, "chunk_size": CHUNK_SIZE,
            "camera": {"image_size": [1280, 720], "focal_px": 1920.0,
                       "principal_px": [640.0, 360.0]},
            "cube_side_mm": 57.0, "distance_sides": [5.0, 20.0],
            "independent_geometry_seed_first": INDEPENDENT_GEOMETRY_SEED_FIRST,
            "seed_check": verify_disjoint(), "resources": resources(),
            "generator_source": str(V041 / "tools" / "pose_speedup_v041" /
                                    "build_distance500.py")}


def allowed_to_generate() -> dict:
    if not DECISION.is_file():
        raise RuntimeError("v0.6.6 has not made a decision yet")
    decision = json.loads(DECISION.read_text(encoding="utf-8"))
    if decision.get("execute_067") is not True:
        raise RuntimeError("v0.6.6 did not authorize the optional experiment")
    return decision


def rewrite_and_check_chunk(folder: Path, split: str, start: int,
                            count: int, geometry_seed: int) -> None:
    names = ("observations.jsonl", "hidden_gt.jsonl", "error_lineage.jsonl")
    for name in names:
        path = folder / name
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if len(rows) != count:
            raise RuntimeError(f"Wrong row count in {path}: {len(rows)}")
        for local, row in enumerate(rows):
            row["frame_key"] = f"v067_{split}:{start + local:05d}"
            if name == "hidden_gt.jsonl" and int(row["scene"]["seed"]) != geometry_seed + local:
                raise RuntimeError(f"Wrong geometry seed at {path}, row {local}")
        temp = path.with_suffix(".jsonl.tmp")
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(path)


def generate(split: str, chunk_start: int = 0, chunk_stop: int | None = None) -> None:
    decision = allowed_to_generate()
    verify_disjoint()
    if split not in SPLITS:
        raise ValueError(split)
    # The old builder fixes COUNT=500. Parameterize it only in this new
    # process and generate bounded chunks to avoid holding 10000 scenes at once.
    # Every original scene receives the registered raw seed start + global id.
    sys.path.insert(0, str(V041))
    sys.path.insert(0, str(REPO))
    import numpy as np
    from tools.pose_speedup_v041 import build_distance500 as builder

    spec = SPLITS[split]
    count = int(spec["count"])
    number_of_chunks = (count + CHUNK_SIZE - 1) // CHUNK_SIZE
    if chunk_stop is None:
        chunk_stop = number_of_chunks
    if not 0 <= chunk_start < chunk_stop <= number_of_chunks:
        raise ValueError("Invalid chunk interval")
    target = OUT / split
    target.mkdir(parents=True, exist_ok=True)
    manifest = {"split": split, "count": count,
                "master_seed": int(spec["master_seed"]),
                "raw_geometry_seeds": list(planned_seeds(split)),
                "decision": decision, "chunks": []}
    for number in range(chunk_start, chunk_stop):
        start = number * CHUNK_SIZE
        chunk_count = min(CHUNK_SIZE, count - start)
        folder = target / f"chunk_{number:03d}"
        complete = folder / "config.json"
        geometry_seed = int(spec["geometry_seed_first"]) + start
        # Independent deterministic streams for distance and real-error draws.
        sequence = np.random.SeedSequence([int(spec["master_seed"]), number])
        error_seed, distance_seed = [int(x) for x in sequence.generate_state(2)]
        if complete.is_file():
            cfg = json.loads(complete.read_text(encoding="utf-8"))
            if (int(cfg["count"]) != chunk_count or
                    int(cfg["geometry_seed"]) != geometry_seed or
                    int(cfg["error_seed"]) != error_seed or
                    int(cfg["distance_seed"]) != distance_seed):
                raise RuntimeError(f"Existing chunk has different seeds: {folder}")
        else:
            if folder.exists() and any(folder.iterdir()):
                raise RuntimeError(f"Incomplete chunk exists: {folder}")
            old_count, old_argv = builder.COUNT, sys.argv
            try:
                builder.COUNT = chunk_count
                sys.argv = ["build_distance500", "--out", str(folder),
                            "--geometry-seed", str(geometry_seed),
                            "--error-seed", str(error_seed),
                            "--distance-seed", str(distance_seed),
                            "--focal-px", "1920"]
                builder.main()
            finally:
                builder.COUNT, sys.argv = old_count, old_argv
        rewrite_and_check_chunk(folder, split, start, chunk_count, geometry_seed)
        manifest["chunks"].append({"folder": str(folder),
                                  "global_first": start,
                                  "count": chunk_count,
                                  "geometry_seed_first": geometry_seed,
                                  "geometry_seed_last": geometry_seed + chunk_count - 1,
                                  "error_seed": error_seed,
                                  "distance_seed": distance_seed})
        manifest_name = ("manifest.json" if chunk_start == 0 and
                         chunk_stop == number_of_chunks else
                         f"manifest_chunks_{chunk_start:03d}_{chunk_stop:03d}.json")
        write_json(target / manifest_name, manifest)
        print(f"{split}: {start + chunk_count}/{count}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", choices=tuple(SPLITS))
    parser.add_argument("--chunk-start", type=int, default=0)
    parser.add_argument("--chunk-stop", type=int)
    args = parser.parse_args()
    if args.generate:
        generate(args.generate, args.chunk_start, args.chunk_stop)
    else:
        print(json.dumps(plan(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
