"""Ordered v0.7 stage entry point. Phase modules own their own implementation."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]


def run_phase(number: int):
    # Pass an empty stage argument list: otherwise a stage parser sees the
    # parent CLI token (for example ``phase071``) as its own step name.
    importlib.import_module(f"pose_v07.phase{number:03d}").main([])
    status = WORK / f"artifacts/{number:03d}/STATUS.json"
    if not status.is_file():
        raise RuntimeError(f"Phase {number} did not write STATUS.json")
    result = json.loads(status.read_text(encoding="utf-8"))
    if result.get("status") not in ("complete", "skipped"):
        raise RuntimeError(f"Phase {number} ended with status {result.get('status')!r}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=[*(f"phase{i:03d}" for i in range(71, 77)), "run_all"])
    args, rest = parser.parse_known_args()
    if args.phase == "run_all":
        for number in range(71, 77):
            previous = WORK / f"artifacts/{number-1:03d}/STATUS.json"
            if number > 71 and not previous.is_file():
                raise RuntimeError(f"Previous phase {number-1} missing")
            run_phase(number)
    else:
        number = int(args.phase[5:])
        if rest:
            module = importlib.import_module(f"pose_v07.phase{number:03d}")
            module.main(rest)
        else:
            run_phase(number)


if __name__ == "__main__":
    main()
