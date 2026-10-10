"""Run the frozen R2 1024-system generator on a supplied observation file."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import pathlib
import shutil
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", type=pathlib.Path, required=True)
    parser.add_argument("--out-root", type=pathlib.Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parents[2]
    source = root / "artifacts/top16_recall_improve_r1/03_generation_coverage/run_generation.py"
    spec = importlib.util.spec_from_file_location("frozen_r2_generation", source)
    if spec is None or spec.loader is None:
        raise ImportError(source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    input_dir = args.out_root / "_input"
    input_dir.mkdir(parents=True, exist_ok=True)
    canonical = input_dir / "observations.jsonl"
    if canonical.exists():
        if hashlib.sha256(canonical.read_bytes()).digest() != hashlib.sha256(args.observations.read_bytes()).digest():
            raise RuntimeError("fixed-pool observation input changed")
    else:
        shutil.copyfile(args.observations, canonical)
    module.V3 = input_dir
    old = sys.argv
    try:
        sys.argv = [str(source), "--config", "R2_GEN_A1_union1024", "--shard", str(args.shard),
                    "--shards", str(args.shards), "--out-root", str(args.out_root)]
        return int(module.main())
    finally:
        sys.argv = old


if __name__ == "__main__":
    raise SystemExit(main())
