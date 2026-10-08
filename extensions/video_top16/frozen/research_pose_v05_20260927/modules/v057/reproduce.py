"""Single entry command for the final R1 experiment; reruns warm timing."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODSEYE = ROOT.parent
REPO = GODSEYE / "handoff_20260910/rubiks-cube-perception"
OUT = ROOT / "artifacts/v0.5.7/final_r1"
BASE = GODSEYE / "research_pose_v0421_20260927/artifacts/20260927_run001/S5_continuous_full/pose/B"
CFG = OUT / "final_config.json"


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = ";".join(str(path) for path in (
        ROOT, GODSEYE / "research_pose_v0421_20260927",
        GODSEYE / "research_pose_v042_20260927",
        GODSEYE / "research_pose_v041_20260927", REPO))
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    steps = [
        ("modules.v057.final_runner", "structure"),
        ("modules.v057.final_runner", "fixed100", "--config", str(CFG)),
        ("modules.v057.final_runner", "quality500", "--config", str(CFG)),
        ("modules.v057.final_runner", "timing500", "--config", str(CFG)),
        ("modules.v057.check_final_coordinates",),
        ("modules.v057.audit_acceptance", "--results", str(OUT / "results500.jsonl"),
         "--latency", str(OUT / "latency500_3runs.csv"),
         "--coordinates", str(OUT / "coordinate_checks.csv"),
         "--reference", str(BASE), "--output", str(OUT / "acceptance.json")),
        ("modules.v057.summarize_final",),
    ]
    for step in steps:
        command = [sys.executable, "-m", *step]
        print("Running", step[0], *step[1:], flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
