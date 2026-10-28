"""Run the two authorized keypoint alignment experiments once on Linux.

The detached supervisor freezes launch inputs, accounts for both runs in the
existing training ledger, and enforces a process wall limit. It never retries
training and never changes deployed weights. Review is the default.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.run_cube_cascade_training import atomic, digest, now, terminate_group

EXPERIMENT = "cube_points_roi_v3"
PROFILES = ("roi_finetune", "roi_distill")
ACTIVE = {"STARTING", "RUNNING"}


def verify_package(package: Path, expected: str) -> None:
    manifest = package / "package_manifest.json"
    if digest(manifest) != expected:
        raise ValueError("package manifest SHA mismatch")
    entries = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    if not entries or len({e["path"] for e in entries}) != len(entries):
        raise ValueError("empty or duplicate package members")
    for entry in entries:
        relative = Path(entry["path"])
        target = (package / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not target.is_relative_to(package.resolve()):
            raise ValueError("unsafe package member")
        if digest(target) != entry["sha256"]:
            raise ValueError(f"package member changed: {relative}")


def check_budget(ledger: dict, required: int) -> None:
    numbers = [r["full_training_number"] for r in ledger["runs"]]
    if len(set(numbers)) != len(numbers):
        raise ValueError("duplicate training ledger identities")
    if len(numbers) + required > int(ledger["full_training_limit"]):
        raise ValueError("alignment experiments exceed the existing training budget")
    if any(r.get("status") in ACTIVE for r in ledger["runs"]):
        raise ValueError("another recorded experiment is active")


def update_run(ledger_path: Path, number: int, changes: dict) -> dict:
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    entries = [r for r in ledger["runs"] if r["full_training_number"] == number]
    if len(entries) != 1 or entries[0].get("experiment") != EXPERIMENT:
        raise ValueError("training ledger run identity changed")
    entries[0].update(changes)
    atomic(ledger_path, ledger)
    return dict(entries[0])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-root", required=True, type=Path)
    p.add_argument("--dataset-root", required=True, type=Path)
    p.add_argument("--nano-model", required=True, type=Path)
    p.add_argument("--source-manifest", required=True, type=Path)
    p.add_argument("--frozen-baseline", required=True, type=Path)
    p.add_argument("--v1-evaluation", required=True, type=Path)
    p.add_argument("--exposure-audit", required=True, type=Path)
    p.add_argument("--package-manifest-sha256", required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    root, package = a.experiment_root.resolve(), ROOT.resolve()
    dataset = a.dataset_root.resolve()
    if not dataset.is_relative_to(root / "datasets"):
        raise ValueError("dataset must be under the experiment datasets directory")
    verify_package(package, a.package_manifest_sha256)
    records = root / "launch_records" / EXPERIMENT
    smoke_path = records / 'smoke_test.json'
    smoke = json.loads(smoke_path.read_text())
    if (smoke['status'] != 'PASS' or smoke['optimizer_steps'] != 0
            or not smoke['student_gradient_present'] or not smoke['teacher_gradient_absent']
            or not smoke['EMA_teacher_absent'] or smoke['teacher_audit']['eligible_anchors'] <= 0):
        raise ValueError('real training-crop gradient and teacher-isolation smoke must pass first')
    run_root = root / "runs" / EXPERIMENT
    ledger_path = root / "training_ledger.json"
    data_hash = digest(dataset / "dataset_manifest.json")
    artifact_hash = digest(dataset / "artifact_manifest.json")
    model_hash = digest(a.nano_model)
    evaluation_inputs = [smoke_path, a.source_manifest, a.exposure_audit,
                         a.frozen_baseline / "summary.json", a.frozen_baseline / "frames.jsonl",
                         a.v1_evaluation / "summary.json", a.v1_evaluation / "frames.jsonl"]
    evaluation_hashes = {str(path.resolve()): digest(path) for path in evaluation_inputs}
    commands = {
        profile: [sys.executable, "-u", "tools/train_cube_points_roi_v3.py",
                  "--profile", profile, "--dataset-root", str(dataset),
                  "--output-root", str(run_root), "--model", str(a.nano_model.resolve()),
                  "--model-sha256", model_hash, "--dataset-manifest-sha256", data_hash,
                  "--artifact-manifest-sha256", artifact_hash,
                  "--review-output", str(records / f"{profile}_executed_review.json"), "--execute"]
        for profile in PROFILES
    }
    check_budget(json.loads(ledger_path.read_text(encoding="utf-8")), len(PROFILES))
    plan = {"schema": "cube-points-roi-supervisor-v3", "created_at_utc": now(),
            "profiles": list(PROFILES), "commands": commands,
            "dataset_manifest_sha256": data_hash, "artifact_manifest_sha256": artifact_hash,
            "source_model_sha256": model_hash, "package_manifest_sha256": a.package_manifest_sha256,
            "per_run_wall_seconds_limit": 43200, "training_device": "one A6000 sequentially",
            "inference_acceptance_device": "current_notebook_CPU", "automatic_retry": False,
            "deployment": "NONE", "evaluation_inputs": evaluation_hashes,
            "evaluation": "both checkpoints on frozen original-image ROIs; no model deployment"}
    if not a.execute:
        print(json.dumps(plan, indent=2))
        return
    import fcntl
    lock = (root / ".cube_points_roi_v3.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    records.mkdir(parents=True, exist_ok=True)
    status_path = records / "status.json"
    if status_path.exists() or run_root.exists():
        raise ValueError("one-shot experiment already exists; automatic restart forbidden")
    # Both architecture/data reviews must complete before a single optimizer step.
    for profile in PROFILES:
        review_command = commands[profile][:-1]
        review_command[-1] = str(records / f"{profile}_preflight.json")
        with (records / f"{profile}_preflight.log").open("xb") as log:
            subprocess.run(review_command, cwd=package, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
    reviews = [json.loads((records / f'{profile}_preflight.json').read_text()) for profile in PROFILES]
    if reviews[0]['training_args'] != reviews[1]['training_args']:
        raise ValueError('paired training arguments differ')
    if reviews[0]['model']['initialization'] != reviews[1]['model']['initialization']:
        raise ValueError('paired warm-start states differ')
    check_budget(json.loads(ledger_path.read_text(encoding="utf-8")), len(PROFILES))
    atomic(records / "launch_plan.json", plan)
    state = {"status": "RUNNING", "pid": os.getpid(), "started_at_utc": now(), "runs": []}
    atomic(status_path, state)
    active, number = None, None

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        for profile in PROFILES:
            verify_package(package, a.package_manifest_sha256)
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            check_budget(ledger, 1)
            number = max((r["full_training_number"] for r in ledger["runs"]), default=0) + 1
            entry = {"full_training_number": number, "full_training_budget": ledger["full_training_limit"],
                     "experiment": EXPERIMENT, "profile": profile, "stage": "points", "status": "STARTING",
                     "command": commands[profile], "cwd": str(package), "output": str(run_root / profile),
                     "started_at_utc": now(), "GPU_count": 1, "max_GPU_hours": 12,
                     "inference_acceptance_device": "notebook_CPU", "quality_gate": "NOT_EVALUATED_NOT_DEPLOYED",
                     "package_manifest_sha256": a.package_manifest_sha256,
                     "dataset_manifest_sha256": data_hash, "model_sha256": model_hash}
            ledger["runs"].append(entry)
            atomic(ledger_path, ledger)
            started = time.monotonic()
            with (records / f"{profile}.log").open("xb") as log:
                active = subprocess.Popen(commands[profile], cwd=package, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                update_run(ledger_path, number, {"status": "RUNNING", "pid": active.pid, "active_pid": active.pid})
                state.update(active_profile=profile, active_pid=active.pid)
                atomic(status_path, state)
                try:
                    code = active.wait(timeout=43200)
                except subprocess.TimeoutExpired:
                    terminate_group(active)
                    code = 124
            active = None
            run = run_root / profile
            best = run / "weights/best.pt"
            point_best = run / "weights/best_points.pt"
            completed = run / "bounded_run_manifest.json"
            success = code == 0 and all(p.is_file() for p in (best, point_best, completed))
            changes = {"status": "COMPLETED" if success else "FAILED", "active_pid": None,
                       "exit_code": code, "finished_at_utc": now(), "wall_seconds": time.monotonic() - started,
                       "quality_gate": "PENDING_POINT_EVALUATION_NOT_DEPLOYED"}
            for key, path in (("best_checkpoint", best), ("best_points_checkpoint", point_best)):
                if path.is_file():
                    changes[key] = {"path": str(path), "sha256": digest(path)}
            entry = update_run(ledger_path, number, changes)
            state["runs"].append(entry)
            atomic(status_path, state)
            number = None
            if not success:
                raise RuntimeError(f"{profile} failed (exit {code}); remaining training cancelled")
        evaluation_root = root / "evaluations" / EXPERIMENT
        for path, frozen_hash in evaluation_hashes.items():
            if digest(path) != frozen_hash:
                raise ValueError(f"evaluation input changed: {path}")
        state.update(status="TRAINING_COMPLETED_EVALUATING", evaluations=[])
        atomic(status_path, state)
        for profile in PROFILES:
            run = run_root / profile
            command = [sys.executable, "-u", "tools/evaluate_cube_points_roi_v3.py", "evaluate-profile",
                       "--profile", profile, "--best", str(run / "weights/best.pt"),
                       "--best-points", str(run / "weights/best_points.pt"),
                       "--manifest", str(a.source_manifest), "--frozen-baseline", str(a.frozen_baseline),
                       "--v1-evaluation", str(a.v1_evaluation), "--exposure-audit", str(a.exposure_audit),
                       "--output", str(evaluation_root / profile), "--device", "0"]
            state.update(active_profile=f"evaluation_{profile}", evaluation_command=command)
            atomic(status_path, state)
            with (records / f"{profile}_evaluation.log").open("xb") as log:
                active = subprocess.Popen(command, cwd=package, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                state["active_pid"] = active.pid
                atomic(status_path, state)
                try:
                    code = active.wait(timeout=3600)
                except subprocess.TimeoutExpired:
                    terminate_group(active)
                    code = 124
            active = None
            evaluation_entry = {"profile": profile, "exit_code": code, "output": str(evaluation_root / profile)}
            report_path = evaluation_root / profile / "profile_report.json"
            if report_path.is_file():
                evaluation_entry["profile_report_sha256"] = digest(report_path)
            state["evaluations"].append(evaluation_entry)
            atomic(status_path, state)
            if code != 0:
                raise RuntimeError(f"{profile} evaluation failed (exit {code}); trained weights preserved")
        comparison = evaluation_root / "comparison.json"
        command = [sys.executable, "tools/evaluate_cube_points_roi_v3.py", "compare-profiles",
                   "--roi-finetune", str(evaluation_root / "roi_finetune"),
                   "--roi-distill", str(evaluation_root / "roi_distill"), "--output", str(comparison)]
        with (records / "comparison.log").open("xb") as log:
            subprocess.run(command, cwd=package, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, timeout=300, check=True)
        for entry in state["runs"]:
            update_run(ledger_path, entry["full_training_number"],
                       {"quality_gate": "COMPONENT_EVALUATED_NOT_DEPLOYED",
                        "quality_evaluation": str(evaluation_root / entry["profile"] / "profile_report.json")})
        state.update(status="COMPLETED_COMPONENTS_ONLY", comparison=str(comparison), comparison_sha256=digest(comparison),
                     facelet_acceptance="NOT_EVALUATED_NO_INDEPENDENT_FACELET_GT",
                     notebook_latency_acceptance="PENDING_LOCAL_CPU_MEASUREMENT")
    except BaseException as exc:
        if active is not None:
            terminate_group(active)
        if number is not None:
            update_run(ledger_path, number, {"status": "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                                          "active_pid": None, "finished_at_utc": now(), "error": str(exc)})
        state.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", error=str(exc))
        raise
    finally:
        state.update(active_pid=None, active_profile=None, finished_at_utc=now())
        atomic(status_path, state)


if __name__ == "__main__":
    main()
