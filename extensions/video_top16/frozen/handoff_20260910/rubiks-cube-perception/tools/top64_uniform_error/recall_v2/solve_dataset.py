"""recall_v2 solve entry — full content contract and verifiable resume.

GTR-v1 section 3 step 6 and section 10.  Candidate generation itself still calls
the frozen legacy ``solve_observation`` so that P0/P1 can compare against the
existing baseline without the algorithm moving underneath the comparison.  What
changes here is the *contract*: the recorded provenance now covers the real
import closure, the external D4 template bank and the native kernel, and a
resume is refused when any of them has drifted.

Run from the repository root::

    python -m tools.top64_uniform_error.recall_v2.solve_dataset \
        --input <observations.jsonl> --config <config.json> --output <run_dir>
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

from tools.top64_uniform_error.solver import solve_observation

from . import contracts
from .contracts import build_contract, verify_against

CONTRACT_NAME = "run_contract.json"
PREDICTIONS_NAME = "predictions.jsonl"
STATUS_NAME = "status.json"


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),
                    encoding="utf-8")


def append_jsonl(stream, value) -> None:
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False,
                            separators=(",", ":")) + "\n")
    stream.flush()


def load_records(input_path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(input_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"{input_path}:{number} is not valid JSON: {error}") from error
    return rows


def prepare_output(output: Path, contract: dict, resume: bool) -> list[dict]:
    """Create or validate the run directory; return already-completed rows."""
    contract_path = output / CONTRACT_NAME
    rows_path = output / PREDICTIONS_NAME
    if not output.exists():
        output.mkdir(parents=True)
        write_json(contract_path, contract)
        return []
    if not resume:
        raise FileExistsError(
            f"{output} exists; pass --resume to continue it, or choose a new directory")
    if not contract_path.exists():
        raise FileNotFoundError(f"{output} has no {CONTRACT_NAME}; cannot resume")
    mismatches = verify_against(contract_path, contract)
    if mismatches:
        raise RuntimeError(
            "resume refused: the run contract no longer matches the current "
            f"workspace on {mismatches}. Re-run into a new directory instead of "
            "mixing results produced by different solver bodies.")
    if not rows_path.exists():
        return []
    return [json.loads(line) for line in
            rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.offset < 0 or args.stride <= 0:
        raise ValueError("invalid offset/stride")

    contracts.import_solver_chain()
    contract = build_contract(args.input, args.config, args.offset, args.stride, args.limit)
    duplicates = contract["input"]["duplicate_frame_keys"]
    if duplicates:
        raise ValueError(f"duplicate frame_key in input (section 1.2): {duplicates[:5]}")

    rows_path = args.output / PREDICTIONS_NAME
    completed_rows = prepare_output(args.output, contract, args.resume)

    records = load_records(args.input)[args.offset::args.stride]
    if args.limit is not None:
        records = records[:args.limit]

    done = {row["frame_key"] for row in completed_rows}
    if len(done) != len(completed_rows):
        raise RuntimeError("existing predictions contain duplicate frame_key values")

    write_json(args.output / "preflight.json", {
        "python": sys.version,
        "platform": platform.platform(),
        "state": "READY",
        "solver_entry": f"{solve_observation.__module__}.{solve_observation.__name__}",
    })

    mode = "a" if rows_path.exists() else "x"
    completed = len(completed_rows)
    try:
        with rows_path.open(mode, encoding="utf-8") as stream:
            for record in records:
                if record["frame_key"] in done:
                    continue
                started = time.perf_counter()
                try:
                    result = solve_observation(record, contract["config"]["value"])
                    row = {"frame_key": record["frame_key"], **result}
                except Exception as error:  # noqa: BLE001 - recorded per frame
                    row = {"frame_key": record.get("frame_key"), "status": "INPUT_ERROR",
                           "error": str(error), "traceback": traceback.format_exc(),
                           "candidates": [],
                           "timings": {"total_ms": 1000 * (time.perf_counter() - started)}}
                append_jsonl(stream, row)
                completed += 1
                write_json(args.output / STATUS_NAME,
                           {"state": "RUNNING", "completed": completed,
                            "last_frame": row["frame_key"]})
                print(json.dumps({"completed": completed, "status": row["status"],
                                  "candidates": len(row["candidates"]),
                                  "ms": round(row["timings"]["total_ms"], 1)}), flush=True)
        write_json(args.output / STATUS_NAME,
                   {"state": "COMPLETE", "completed": completed})
    except BaseException as error:
        write_json(args.output / STATUS_NAME,
                   {"state": "FAILED", "completed": completed, "error": str(error),
                    "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
