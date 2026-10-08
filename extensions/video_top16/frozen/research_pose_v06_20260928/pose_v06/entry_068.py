"""Research-only single-observation entry; no GT or file-based prediction replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .run_068 import REFERENCE, frozen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("v05", "v06"), required=True)
    parser.add_argument("--observation", type=Path, required=True)
    args = parser.parse_args()
    observation = json.loads(args.observation.read_text(encoding="utf-8"))
    if args.variant == "v05":
        from modules.v057.final_runner import Pipeline
        pipeline = Pipeline(Path(REFERENCE["reference_final_config"]))
    else:
        from .composition_066 import Options, Pipeline
        choice = frozen()
        stage = json.loads(Path(choice["stage_config"]).read_text(encoding="utf-8"))
        pipeline = Pipeline(REFERENCE["reference_final_config"], Options(**stage["options"]))
    prediction, selection, times = pipeline.infer(observation)
    print(json.dumps({"prediction": prediction, "selection": selection,
                      "timings_ms": times}, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
