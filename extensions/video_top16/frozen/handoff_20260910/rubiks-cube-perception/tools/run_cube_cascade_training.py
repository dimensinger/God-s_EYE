"""Run the three authorized cascade experiments once, independently of SSH.

Launch this supervisor with redirected stdio and start_new_session=True. It
records each training against the existing budget, never retries failed stages,
and never restarts the abandoned full-frame point experiment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


STAGES = ("locator", "points", "segmentation")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic(path, value):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def terminate_group(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def update_run(ledger_path, number, changes):
    """Merge this run into the current ledger, retaining other run updates."""
    ledger = json.loads(ledger_path.read_text())
    matches = [item for item in ledger["runs"] if item["full_training_number"] == number]
    if len(matches) != 1 or matches[0].get("experiment") != "cube_cascade_v1":
        raise RuntimeError("current cascade run identity changed in ledger")
    matches[0].update(changes)
    atomic(ledger_path, ledger)
    return dict(matches[0])


def main():
    import fcntl  # Supervisor runs only on the Linux training host.

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-root", required=True, type=Path)
    p.add_argument("--dataset-root", required=True, type=Path)
    p.add_argument("--source-manifest", required=True, type=Path)
    p.add_argument("--nano-model", required=True, type=Path)
    p.add_argument("--seg-model", required=True, type=Path)
    p.add_argument("--package-manifest-sha256", required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    root = a.experiment_root.resolve()
    package = Path(__file__).resolve().parents[1]
    package_manifest = package / "package_manifest.json"
    if digest(package_manifest) != a.package_manifest_sha256:
        raise ValueError("package manifest changed")
    frozen = json.loads(package_manifest.read_text())
    for entry in frozen["files"]:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe package member")
        if digest(package / relative) != entry["sha256"]:
            raise ValueError(f"package file changed: {relative}")
    if not a.dataset_root.resolve().is_relative_to(root / "datasets"):
        raise ValueError("dataset must be under experiment datasets")
    source_hash = digest(a.source_manifest)
    data_hash = digest(a.dataset_root / "dataset_manifest.json")
    artifacts_hash = digest(a.dataset_root / "artifact_manifest.json")
    models = {"locator": a.nano_model, "points": a.nano_model, "segmentation": a.seg_model}
    hashes = {s: digest(v) for s, v in models.items()}
    run_root = root / "runs" / "cube_cascade_v1"
    records = root / "launch_records" / "cube_cascade_v1"
    commands = {}
    for stage in STAGES:
        commands[stage] = [
            sys.executable, "-u", "tools/train_cube_cascade_stage.py",
            "--stage", stage, "--dataset-root", str(a.dataset_root),
            "--output-root", str(run_root), "--model", str(models[stage]),
            "--model-sha256", hashes[stage],
            "--dataset-manifest-sha256", data_hash,
            "--artifact-manifest-sha256", artifacts_hash,
            "--review-output", str(records / f"{stage}_review.json"),
            "--execute",
        ]
    plan = {"schema": "cube-cascade-supervisor-v1", "created_at_utc": now(),
            "commands": commands, "dataset_manifest_sha256": data_hash,
            "artifact_manifest_sha256": artifacts_hash,
            "source_manifest_sha256": source_hash,
            "package_manifest_sha256": a.package_manifest_sha256,
            "per_stage_wall_seconds_limit": 43200, "inference_device": "notebook_CPU",
            "automatic_retry": False, "training_stages": list(STAGES)}
    if not a.execute:
        print(json.dumps(plan, indent=2))
        return
    records.mkdir(parents=True, exist_ok=True)
    lock = (root / ".cube_cascade_v1.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = records / "status.json"
    if status_path.exists() or run_root.exists():
        raise RuntimeError("one-shot run already exists; refusing automatic restart")
    ledger_path = root / "training_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    if len(ledger["runs"]) + 3 > ledger["full_training_limit"]:
        raise RuntimeError("three stages exceed existing full-training budget")
    if any(x.get("status") in {"RUNNING", "STARTING"} for x in ledger["runs"]):
        raise RuntimeError("another recorded experiment is active")
    atomic(records / "launch_plan.json", plan)
    state = {"status": "RUNNING", "pid": os.getpid(), "started_at_utc": now(), "stages": []}
    atomic(status_path, state)
    active = None
    current_run_number = None

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        for stage in STAGES:
            # Re-read instead of silently replacing a ledger changed externally.
            ledger = json.loads(ledger_path.read_text())
            if len(ledger["runs"]) >= ledger["full_training_limit"]:
                raise RuntimeError("training budget exhausted")
            if any(x.get("status") in {"RUNNING", "STARTING"} for x in ledger["runs"]):
                raise RuntimeError("another recorded experiment became active")
            n = len(ledger["runs"]) + 1
            entry = {"full_training_number": n, "full_training_budget": ledger["full_training_limit"],
                     "status": "STARTING", "stage": stage, "experiment": "cube_cascade_v1",
                     "command": commands[stage], "cwd": str(package), "output": str(run_root / stage),
                     "started_at_utc": now(), "GPU_count": 1, "max_GPU_hours": 12,
                     "inference_acceptance_device": "notebook_CPU", "quality_gate": "NOT_EVALUATED",
                     "package_manifest_sha256": a.package_manifest_sha256,
                     "dataset_manifest_sha256": data_hash, "model_sha256": hashes[stage]}
            ledger["runs"].append(entry)
            current_run_number = n
            atomic(ledger_path, ledger)
            with (records / f"{stage}.log").open("xb") as log:
                active = subprocess.Popen(commands[stage], cwd=package, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                entry = update_run(ledger_path, n, {"status": "RUNNING", "pid": active.pid, "active_pid": active.pid})
                state.update(active_stage=stage, active_pid=active.pid)
                atomic(status_path, state)
                started = time.monotonic()
                try:
                    code = active.wait(timeout=43200)
                except subprocess.TimeoutExpired:
                    terminate_group(active)
                    code = 124
            checkpoint = run_root / stage / "weights" / "best.pt"
            success = code == 0 and checkpoint.is_file()
            entry.update(status="COMPLETED" if success else "FAILED", exit_code=code,
                         active_pid=None, finished_at_utc=now(),
                         wall_seconds=time.monotonic() - started,
                         quality_gate="PENDING_CASCADE_EVALUATION_NOT_DEPLOYED")
            if checkpoint.is_file():
                entry["best_checkpoint"] = {"path": str(checkpoint), "sha256": digest(checkpoint)}
            entry = update_run(ledger_path, n, entry)
            state["stages"].append(dict(entry))
            atomic(status_path, state)
            active = None
            current_run_number = None
            if not success:
                raise RuntimeError(f"{stage} failed (exit {code}); downstream training cancelled")
        state.update(status="TRAINING_COMPLETED_EVALUATING", active_stage="evaluation", active_pid=None)
        atomic(status_path, state)
        evaluation = root / "evaluations" / "cube_cascade_v1_development"
        command = [sys.executable, "-u", "tools/evaluate_cube_cascade.py", "--manifest", str(a.source_manifest),
                   "--locator", str(run_root / "locator/weights/best.pt"),
                   "--points", str(run_root / "points/weights/best.pt"),
                   "--segmentation", str(run_root / "segmentation/weights/best.pt"),
                   "--output", str(evaluation), "--device", "0"]
        state["evaluation_command"] = command
        atomic(status_path, state)
        with (records / "evaluation.log").open("xb") as log:
            active = subprocess.Popen(command, cwd=package, stdin=subprocess.DEVNULL, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            state["active_pid"] = active.pid
            atomic(status_path, state)
            try:
                code = active.wait(timeout=3600)
            except subprocess.TimeoutExpired:
                terminate_group(active)
                code = 124
        active = None
        state.update(status="COMPLETED_COMPONENTS_ONLY" if code == 0 else "TRAINED_EVALUATION_FAILED",
                     evaluation_exit_code=code, evaluation_output=str(evaluation),
                     facelet_acceptance="NOT_EVALUATED_NO_INDEPENDENT_FACELET_GT",
                     notebook_latency_acceptance="PENDING_LOCAL_CPU_MEASUREMENT")
        if (evaluation / "summary.json").is_file():
            state["evaluation_summary_sha256"] = digest(evaluation / "summary.json")
    except BaseException as exc:
        if active is not None:
            terminate_group(active)
        if current_run_number is not None:
            update_run(ledger_path, current_run_number,
                       {"status": "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                        "active_pid": None, "finished_at_utc": now(), "error": str(exc)})
        state.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", error=str(exc))
        raise
    finally:
        state.update(active_pid=None, finished_at_utc=now())
        atomic(status_path, state)


if __name__ == "__main__":
    main()
