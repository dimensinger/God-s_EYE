"""Review or execute the one-shot run-3 -> run-4 training dependency.

The default mode is review-only.  ``--execute`` waits without using a GPU for
the current, frozen run-3 resume process to exit, verifies its completion
marker, atomically advances the training ledger, and launches the already
frozen segmentation command exactly once.  A failed or cancelled launch is
recorded and is never retried by this helper.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time


DEFAULT_EXPERIMENT_ROOT = Path(
    "/home/AI_code/GodsEye_v1/figures/cube_cpu_20260911"
)
RUN3_OUTPUT_NAME = "yolov8n_p2_grouped_seed20260911_01"
RUN4_OUTPUT_NAME = "yolo11n_seg_roi_grouped_seed20260911_01"
RUN3_RESUME_PID = 2824061
RUN3_ORIGINAL_PID = 2814167
RUN3_REMAINING_SECONDS = 42764.0
RUN3_EPOCHS = 120
RUN4_EPOCHS = 60
RUN4_TRAINING_HOURS = 10.0
RUN4_TOTAL_HOURS = 12.0


FROZEN_SEGMENTATION_FILES = {
    "configs/yolo11n-seg-roi-grouped-train.yaml":
        "6aaeb0fb94deacc45817a52623c27b9bedc215bd6d9b748c22a3408ab58aba37",
    "launch_review.json":
        "1199f24991fc1dade7751e5a359938545544dd91042fab933aa4347313721e0f",
    "README.md":
        "715ab58e05c88a0573d90371e692ad170aa1d05366f4803b6f3c33ae299ae32f",
    "remote_geometry_audit.json":
        "13b65b3d4300e05973f06d38a6842f531d329c7522608f81ddbf48d795af3a61",
    "remote_materialization_audit.json":
        "246f23fb1ba93816f04109944587f408dfd8d7411e884736ec36649500818a95",
    "test/vision/test_yolo11n_seg_roi_dataset.py":
        "008ee7278c466232068245f40414058815b19fe4be82a107f35cf36cc18b72e2",
    "tools/audit_yolo11n_seg_materialization.py":
        "977205522136ec126f7e5bbbe75f951a34e8d79327725381a37457cd1e0c6d67",
    "tools/prepare_yolo11n_seg_roi_grouped_dataset.py":
        "58925fee495934b9bc228564ae9051efd3d665a17ad60a0140472a1f3092c4ec",
    "tools/train_yolo11n_seg_roi_grouped.py":
        "13a372b2a010dfae0a0670f0e06017d20c813d97d38cc487b1f52db959a85930",
    "tools/ultralytics_training_guard.py":
        "6e70cbe8867b43a8d3d85c07f45ee6b3c9e7624f9ac9fc331344503151991cc0",
}


@dataclass(frozen=True)
class SerialContract:
    dataset_manifest_sha256: str = (
        "7be13a5c01fb61ae115cc04eeddb6fc3527fa7b758ebebe8e74599844911f1a8"
    )
    source_checkpoint_sha256: str = (
        "ebdcebe62555f602829a77fac9e00748e112438f815ee94f0733e5974c8d43e7"
    )
    frozen_checksum_file_sha256: str = (
        "caa18b2a7caa04b136a6ac1a8f31cc9f6d76ab785945893d2dfa6a7179e298bf"
    )
    frozen_package_files: dict[str, str] = None
    run3_dataset_manifest_sha256: str = (
        "0018ecb17d1b2f010c06ac37c49e249b86ff3ec55c9a52d9d6f20a8c460b4e5d"
    )
    run3_checkpoint_sha256: str = (
        "b103a653109551c300a7257fcdff9c62ebb4cfa3f83018c19c82c32b407dec57"
    )
    run3_original_review_sha256: str = (
        "d303a7ce9f08093c1c0146dd65ed1149b4cca8af3af549a12e5b2d61c5bfd1ab"
    )

    def __post_init__(self):
        files = (dict(FROZEN_SEGMENTATION_FILES) if self.frozen_package_files is None
                 else dict(self.frozen_package_files))
        if len(files) != 10:
            raise ValueError("the segmentation package contract must contain exactly 10 files")
        for digest in (self.dataset_manifest_sha256, self.source_checkpoint_sha256,
                       self.frozen_checksum_file_sha256,
                       self.run3_dataset_manifest_sha256,
                       self.run3_checkpoint_sha256,
                       self.run3_original_review_sha256, *files.values()):
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(character not in "0123456789abcdef" for character in digest)):
                raise ValueError("all frozen hashes must be lowercase SHA-256 hex")
        object.__setattr__(self, "frozen_package_files", files)


DEFAULT_CONTRACT = SerialContract()


@dataclass(frozen=True)
class SerialPaths:
    experiment_root: Path
    project_root: Path
    ledger: Path
    run3_output: Path
    run3_launch_record: Path
    run3_original_review: Path
    resume_record: Path
    resume_launch: Path
    resume_review: Path
    resume_state_verified: Path
    resume_completed: Path
    segmentation_package: Path
    segmentation_dataset_manifest: Path
    segmentation_source_checkpoint: Path
    run4_output: Path
    run4_record: Path
    lock_file: Path

    @classmethod
    def from_experiment_root(cls, raw_root):
        root = Path(raw_root).expanduser().resolve()
        if root.name != "cube_cpu_20260911" or root.parent.name != "figures":
            raise ValueError("experiment root must end in figures/cube_cpu_20260911")
        project = root.parent.parent.resolve()
        run3_record = root/"launch_records"/RUN3_OUTPUT_NAME
        resume = run3_record/"resume_01"
        package = root/"launch_packages"/"yolo11n_seg_roi_grouped_v1"
        return cls(
            root, project, root/"training_ledger.json",
            root/"runs"/RUN3_OUTPUT_NAME, run3_record,
            run3_record/"executed_review.json", resume, resume/"launch.json",
            resume/"resume_review.json", resume/"resumed_state_verified.json",
            resume/"resume_completed.json", package,
            root/"datasets"/"yolo11n_seg_roi_grouped_v1"/"dataset_manifest.json",
            project/"models"/"seg_best_edition3.pt",
            root/"runs"/RUN4_OUTPUT_NAME,
            root/"launch_records"/RUN4_OUTPUT_NAME,
            root/".serial_run3_to_run4.lock",
        )


class SerialQueueError(RuntimeError):
    pass


class SerialQueueCancelled(SerialQueueError):
    pass


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise SerialQueueError(f"invalid JSON record: {path}") from error
    if not isinstance(value, dict):
        raise SerialQueueError(f"JSON record must be an object: {path}")
    return value


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2, sort_keys=True)+"\n").encode("utf-8")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _record_helper_event(paths, value):
    """Record controller-level refusals without touching run-4 status.

    Lock contention, review failures, and cancellation before a run-4 process
    exists do not describe that training run.  They therefore use unique
    controller-event files outside the run-4 launch-record directory.
    """
    event_root = paths.experiment_root/"serial_helper_events"
    if not _inside(event_root, paths.experiment_root):
        raise SerialQueueError("helper-event directory escaped experiment root")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    destination = event_root/f"{stamp}_pid{os.getpid()}.json"
    _atomic_json(destination, value)
    return destination


def _inside(path, root):
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def _validate_paths(paths):
    mutable = (
        paths.ledger, paths.run3_output, paths.run3_launch_record,
        paths.resume_record, paths.segmentation_package,
        paths.segmentation_dataset_manifest, paths.run4_output,
        paths.run4_record, paths.lock_file,
    )
    if not all(_inside(path, paths.experiment_root) for path in mutable):
        raise SerialQueueError("all experiment records and outputs must stay inside experiment root")
    # The source checkpoint is the sole read-only path outside the experiment
    # directory and is fixed relative to the same GodsEye project root.
    expected_source = paths.project_root/"models"/"seg_best_edition3.pt"
    if paths.segmentation_source_checkpoint.resolve() != expected_source.resolve():
        raise SerialQueueError("source checkpoint must be the fixed project model")
    if not _inside(paths.segmentation_source_checkpoint, paths.project_root):
        raise SerialQueueError("source checkpoint escaped the GodsEye project root")


def _parse_checksum_file(path):
    result = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        raise SerialQueueError("cannot read frozen segmentation checksum file") from error
    for line in lines:
        pieces = line.split("  ./", 1)
        if len(pieces) != 2 or len(pieces[0]) != 64 or pieces[1] in result:
            raise SerialQueueError("malformed or duplicate frozen checksum entry")
        digest, relative = pieces
        if any(character not in "0123456789abcdef" for character in digest):
            raise SerialQueueError("frozen checksum is not lowercase SHA-256")
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise SerialQueueError("frozen checksum path escapes package")
        result[relative] = digest
    return result


def validate_frozen_segmentation(paths, contract=DEFAULT_CONTRACT):
    _validate_paths(paths)
    package = paths.segmentation_package
    checksum_file = package/"FROZEN_SHA256SUMS.txt"
    if sha256_file(checksum_file) != contract.frozen_checksum_file_sha256:
        raise SerialQueueError("frozen segmentation checksum-file SHA mismatch")
    listed = _parse_checksum_file(checksum_file)
    if listed != contract.frozen_package_files:
        raise SerialQueueError("frozen segmentation 10-file list differs from contract")
    verified = {}
    for relative, expected in sorted(listed.items()):
        path = (package/relative).resolve()
        if not _inside(path, package) or not path.is_file():
            raise SerialQueueError(f"missing or escaping frozen package file: {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise SerialQueueError(f"frozen package SHA mismatch: {relative}")
        verified[relative] = actual
    if sha256_file(paths.segmentation_dataset_manifest) != contract.dataset_manifest_sha256:
        raise SerialQueueError("segmentation dataset manifest SHA mismatch")
    if sha256_file(paths.segmentation_source_checkpoint) != contract.source_checkpoint_sha256:
        raise SerialQueueError("segmentation source checkpoint SHA mismatch")
    launch_review = _read_json(package/"launch_review.json")
    bounds = launch_review.get("bounds", {})
    dataset = launch_review.get("dataset", {})
    source = launch_review.get("source_checkpoint", {})
    counts = dataset.get("verified_list_counts", {})
    if (launch_review.get("status") != "READY_NOT_LAUNCHED"
            or launch_review.get("global_training_run_ordinal") != 4
            or dataset.get("manifest_sha256") != contract.dataset_manifest_sha256
            or source.get("sha256") != contract.source_checkpoint_sha256
            or Path(launch_review.get("run_directory", "")).resolve() != paths.run4_output.resolve()
            or bounds.get("epochs") != RUN4_EPOCHS
            or float(bounds.get("train_time_limit_hours", -1)) != RUN4_TRAINING_HOURS
            or float(bounds.get("total_gpu_hour_budget", -1)) != RUN4_TOTAL_HOURS
            or bounds.get("ultralytics_time_argument", "invalid") is not None
            or counts != {"train.txt": 10975, "development_roi.txt": 412,
                          "development_full.txt": 412}):
        raise SerialQueueError("segmentation launch review differs from frozen run-4 contract")
    if paths.run4_output.exists():
        raise SerialQueueError("run-4 output already exists; automatic retry is forbidden")
    return {
        "checksum_file_sha256": contract.frozen_checksum_file_sha256,
        "verified_file_count": len(verified),
        "dataset_manifest_sha256": contract.dataset_manifest_sha256,
        "source_checkpoint_sha256": contract.source_checkpoint_sha256,
        "launch_review_sha256": verified["launch_review.json"],
    }


def _expected_resume_command(paths, contract):
    return [
        "/usr/bin/timeout", "--signal=TERM", "--kill-after=30s",
        f"{int(RUN3_REMAINING_SECONDS)}s",
        "/home/AI_code/miniconda3/envs/yolo_env/bin/python", "-u",
        "tools/resume_bounded_yolov8n_p2.py",
        "--checkpoint", str(paths.resume_record/"checkpoint_before_resume.pt"),
        "--checkpoint-sha256", contract.run3_checkpoint_sha256,
        "--dataset-manifest-sha256", contract.run3_dataset_manifest_sha256,
        "--original-review", str(paths.run3_original_review),
        "--original-review-sha256", contract.run3_original_review_sha256,
        "--remaining-seconds", str(int(RUN3_REMAINING_SECONDS)),
        "--record-directory", str(paths.resume_record), "--execute",
    ]


def validate_resume_records(paths, contract=DEFAULT_CONTRACT):
    launch = _read_json(paths.resume_launch)
    review = _read_json(paths.resume_review)
    state = _read_json(paths.resume_state_verified)
    expected_command = _expected_resume_command(paths, contract)
    expected_resume_package = (
        paths.experiment_root/"launch_packages"/"yolov8n_p2_resume_v1"
    ).resolve()
    if (launch.get("status") != "RUNNING_RESUME"
            or launch.get("pid") != RUN3_RESUME_PID
            or float(launch.get("remaining_seconds", -1)) != RUN3_REMAINING_SECONDS
            or Path(launch.get("cwd", "")).resolve() != expected_resume_package
            or launch.get("command") != expected_command):
        raise SerialQueueError("current resume launch record differs from frozen run-3 segment")
    expected_review = {
        "status": "RESUMING",
        "logical_training_run": 3,
        "checkpoint": str(paths.resume_record/"checkpoint_before_resume.pt"),
        "checkpoint_sha256": contract.run3_checkpoint_sha256,
        "completed_epochs": 2,
        "next_epoch_one_based": 3,
        "total_epochs_limit": RUN3_EPOCHS,
        "remaining_seconds": RUN3_REMAINING_SECONDS,
        "original_output": str(paths.run3_output),
        "dataset_manifest_sha256": contract.run3_dataset_manifest_sha256,
        "original_review_sha256": contract.run3_original_review_sha256,
    }
    if any(review.get(key) != value for key, value in expected_review.items()):
        raise SerialQueueError("resume review does not describe the current run-3 segment")
    if (state.get("start_epoch_zero_based") != 2
            or state.get("total_epochs") != RUN3_EPOCHS
            or Path(state.get("save_dir", "")).resolve() != paths.run3_output.resolve()
            or not isinstance(state.get("optimizer_states"), int)
            or state["optimizer_states"] <= 0
            or state.get("ultralytics_time", "invalid") is not None):
        raise SerialQueueError("resume state verification is missing or inconsistent")
    checkpoint = paths.resume_record/"checkpoint_before_resume.pt"
    if sha256_file(checkpoint) != contract.run3_checkpoint_sha256:
        raise SerialQueueError("current resume checkpoint SHA mismatch")
    if sha256_file(paths.run3_original_review) != contract.run3_original_review_sha256:
        raise SerialQueueError("run-3 original review SHA mismatch")
    if not paths.run3_output.is_dir():
        raise SerialQueueError("run-3 output directory is missing")
    return launch, review, expected_command


ACTIVE_LEDGER_STATUSES = {"RUNNING", "RUNNING_RESUME", "LAUNCHING"}


def validate_ledger(paths):
    ledger = _read_json(paths.ledger)
    runs = ledger.get("runs")
    if (ledger.get("full_training_limit") != 10 or ledger.get("qat_limit") != 2
            or not isinstance(runs, list) or len(runs) != 3):
        raise SerialQueueError("ledger must contain exactly 3/10 full runs and QAT limit 2")
    if [run.get("full_training_number") for run in runs] != [1, 2, 3]:
        raise SerialQueueError("ledger full-training ordinals must be exactly 1,2,3")
    run3 = runs[2]
    if (run3.get("status") != "RUNNING_RESUME"
            or run3.get("pid") != RUN3_ORIGINAL_PID
            or run3.get("active_pid") != RUN3_RESUME_PID
            or Path(run3.get("output", "")).resolve() != paths.run3_output.resolve()
            or run3.get("epochs_limit") != RUN3_EPOCHS):
        raise SerialQueueError("ledger run 3 does not match the current resume")
    other_running = [run.get("full_training_number") for run in runs[:2]
                     if run.get("status") in ACTIVE_LEDGER_STATUSES]
    if other_running:
        raise SerialQueueError(f"other training runs are active: {other_running}")
    segments = run3.get("resume_segments")
    if not isinstance(segments, list) or not segments:
        raise SerialQueueError("ledger lacks the current run-3 resume segment")
    segment = segments[-1]
    if (segment.get("pid") != RUN3_RESUME_PID
            or segment.get("status") != "RUNNING_RESUME"
            or float(segment.get("remaining_seconds", -1)) != RUN3_REMAINING_SECONDS
            or Path(segment.get("cwd", "")).resolve()
            != (paths.experiment_root/"launch_packages"/"yolov8n_p2_resume_v1").resolve()):
        raise SerialQueueError("ledger resume segment does not match the active process")
    return ledger


def validate_completion_marker(paths, launch, review, contract=DEFAULT_CONTRACT):
    marker = _read_json(paths.resume_completed)
    for key in (
        "logical_training_run", "checkpoint", "checkpoint_sha256",
        "completed_epochs", "next_epoch_one_based", "total_epochs_limit",
        "remaining_seconds", "original_output", "dataset_manifest_sha256",
        "original_review_sha256",
    ):
        if marker.get(key) != review.get(key):
            raise SerialQueueError(f"completion marker differs from current resume review: {key}")
    guard = marker.get("guard")
    if (marker.get("status") != "TRAINING_CALL_RETURNED"
            or not isinstance(guard, dict)
            or guard.get("epochs_limit") != RUN3_EPOCHS
            or not math.isclose(float(guard.get("hours_limit", -1)),
                                RUN3_REMAINING_SECONDS/3600, abs_tol=1e-12)
            or guard.get("ultralytics_time_argument", "invalid") is not None
            or guard.get("clock") != "time.monotonic"
            or marker.get("checkpoint_sha256") != contract.run3_checkpoint_sha256):
        raise SerialQueueError("completion marker lacks the bounded training-return contract")
    try:
        launched_at = datetime.fromisoformat(launch["started_at_utc"]).timestamp()
    except (KeyError, TypeError, ValueError) as error:
        raise SerialQueueError("resume launch timestamp is invalid") from error
    if paths.resume_completed.stat().st_mtime+1 < launched_at:
        raise SerialQueueError("completion marker predates the current resume launch")
    return marker, sha256_file(paths.resume_completed)


def process_state(pid, expected_command):
    """Return ALIVE or EXITED; raise if a live PID belongs to another command."""
    proc = Path("/proc")/str(pid)
    if not proc.exists():
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return "EXITED"
        except PermissionError as error:
            raise SerialQueueError("cannot verify the known resume PID") from error
        if os.name == "nt":
            raise SerialQueueError("execute mode requires Linux /proc PID verification")
    try:
        actual = (proc/"cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        actual = [item.decode("utf-8") for item in actual]
    except (OSError, UnicodeError) as error:
        if not proc.exists():
            return "EXITED"
        raise SerialQueueError("cannot read the known resume PID command") from error
    same_executable = (actual and expected_command
                       and Path(actual[0]).name == Path(expected_command[0]).name)
    if not same_executable or actual[1:] != expected_command[1:]:
        raise SerialQueueError("known resume PID was reused or its command changed")
    return "ALIVE"


CANCEL_MARKERS = (
    "cancel_requested.json", "pause_record.json", "resume_cancelled.json",
    "resume_failed.json", "failure.json",
)


def wait_for_run3(paths, launch, review, expected_command, *, stop_event,
                  max_wait_seconds=RUN3_REMAINING_SECONDS, poll_seconds=30.0,
                  probe=process_state, monotonic=time.monotonic, sleep=time.sleep,
                  contract=DEFAULT_CONTRACT):
    if (not math.isfinite(max_wait_seconds) or not 0 < max_wait_seconds <= RUN3_REMAINING_SECONDS
            or not math.isfinite(poll_seconds) or not 0 < poll_seconds <= 30):
        raise ValueError("wait is limited to 42764 seconds with polling in (0,30]")
    started = monotonic()
    while True:
        if stop_event.is_set():
            raise SerialQueueCancelled("queue cancelled before run 4 launch")
        for name in CANCEL_MARKERS:
            if (paths.resume_record/name).exists():
                raise SerialQueueCancelled(f"upstream resume cancellation marker: {name}")
        state = probe(RUN3_RESUME_PID, expected_command)
        if state == "EXITED":
            if not paths.resume_completed.is_file():
                raise SerialQueueError("run-3 resume exited without resume_completed.json")
            return validate_completion_marker(paths, launch, review, contract)
        if state != "ALIVE":
            raise SerialQueueError(f"unexpected process probe result: {state}")
        # An invalid pre-existing marker is stale even while a new process is
        # active. A valid marker still waits for the recorded PID to exit.
        if paths.resume_completed.exists():
            validate_completion_marker(paths, launch, review, contract)
        elapsed = monotonic()-started
        if elapsed >= max_wait_seconds:
            raise SerialQueueError("run-3 wait exhausted the frozen remaining time")
        sleep(min(poll_seconds, max_wait_seconds-elapsed))


def segmentation_command(paths, contract=DEFAULT_CONTRACT):
    return [
        "/usr/bin/timeout", "--signal=INT", "--kill-after=5m", "12h",
        "/home/AI_code/miniconda3/envs/yolo_env/bin/python",
        str(paths.segmentation_package/"tools"/"train_yolo11n_seg_roi_grouped.py"),
        "--config",
        str(paths.segmentation_package/"configs"/"yolo11n-seg-roi-grouped-train.yaml"),
        "--dataset-manifest-sha256", contract.dataset_manifest_sha256,
        "--source-checkpoint-sha256", contract.source_checkpoint_sha256,
        "--review-output", str(paths.run4_record/"execute_review.json"),
        "--execute",
    ]


@contextmanager
def exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a+b")
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise SerialQueueError("another serial training helper holds the lock") from error
            acquired = True
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise SerialQueueError("another serial training helper holds the lock") from error
            acquired = True
        yield
    finally:
        try:
            if acquired and os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            elif acquired:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()


def _updated_ledger_for_launch(ledger, paths, command, completion_sha, contract):
    value = json.loads(json.dumps(ledger))
    run3 = value["runs"][2]
    completed_at = _utc_now()
    run3["status"] = "TRAINING_CALL_RETURNED"
    run3["completed_resume_pid"] = RUN3_RESUME_PID
    run3["resume_completed_marker"] = str(paths.resume_completed)
    run3["resume_completed_marker_sha256"] = completion_sha
    run3["training_call_returned_at_utc"] = completed_at
    run3["resume_segments"][-1].update({
        "status": "TRAINING_CALL_RETURNED",
        "completion_marker": str(paths.resume_completed),
        "completion_marker_sha256": completion_sha,
        "training_call_returned_at_utc": completed_at,
    })
    value["runs"].append({
        "status": "LAUNCHING",
        "full_training_number": 4,
        "full_training_budget": 10,
        "cwd": str(paths.segmentation_package),
        "output": str(paths.run4_output),
        "command": command,
        "GPU_count": 1,
        "max_GPU_hours": RUN4_TOTAL_HOURS,
        "training_hours_limit": RUN4_TRAINING_HOURS,
        "epochs_limit": RUN4_EPOCHS,
        "inference_acceptance_device": "notebook_CPU",
        "quality_gate": "NOT_YET_EVALUATED",
        "automatic_retry": False,
        "dataset_manifest_sha256": contract.dataset_manifest_sha256,
        "source_checkpoint_sha256": contract.source_checkpoint_sha256,
        "dependency": {
            "logical_training_run": 3,
            "completion_marker": str(paths.resume_completed),
            "completion_marker_sha256": completion_sha,
        },
    })
    return value


def _set_run4_ledger_status(paths, status, **fields):
    ledger = _read_json(paths.ledger)
    runs = ledger.get("runs", [])
    if len(runs) != 4 or runs[-1].get("full_training_number") != 4:
        raise SerialQueueError("cannot update missing run-4 ledger entry")
    runs[-1].update({"status": status, **fields})
    _atomic_json(paths.ledger, ledger)


def _kill_process_group(pid, sent_signal):
    if not hasattr(os, "killpg"):
        raise SerialQueueError("process-group control requires a POSIX host")
    os.killpg(pid, sent_signal)


def stop_child_process(child, *, interrupt_grace_seconds=300.0,
                       term_grace_seconds=30.0, kill_group=_kill_process_group,
                       monotonic=time.monotonic, sleep=time.sleep):
    """Stop the helper-owned process group: INT grace, TERM grace, then KILL."""
    def wait_for(seconds):
        started = monotonic()
        while child.poll() is None and monotonic()-started < seconds:
            sleep(min(1.0, seconds-(monotonic()-started)))
        return child.poll()

    if child.poll() is not None:
        return child.returncode, ()
    sent = []
    for sent_signal, grace in ((signal.SIGINT, interrupt_grace_seconds),
                               (signal.SIGTERM, term_grace_seconds)):
        kill_group(child.pid, sent_signal)
        sent.append(signal.Signals(sent_signal).name)
        if wait_for(grace) is not None:
            return child.returncode, tuple(sent)
    kill_group(child.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    sent.append("SIGKILL")
    child.wait()
    return child.returncode, tuple(sent)


def run_serial_queue(paths, *, execute=False, contract=DEFAULT_CONTRACT,
                     stop_event=None, max_wait_seconds=RUN3_REMAINING_SECONDS,
                     poll_seconds=30.0, probe=process_state,
                     monotonic=time.monotonic, sleep=time.sleep,
                     popen_factory=subprocess.Popen, kill_group=_kill_process_group,
                     interrupt_grace_seconds=300.0, term_grace_seconds=30.0):
    stop_event = threading.Event() if stop_event is None else stop_event
    _validate_paths(paths)
    with exclusive_lock(paths.lock_file):
        static = validate_frozen_segmentation(paths, contract)
        ledger = validate_ledger(paths)
        ledger_sha = sha256_file(paths.ledger)
        launch, resume_review, expected_resume_command = validate_resume_records(paths, contract)
        state = probe(RUN3_RESUME_PID, expected_resume_command)
        if state not in ("ALIVE", "EXITED"):
            raise SerialQueueError(f"unexpected process probe result: {state}")
        marker = marker_sha = None
        if state == "EXITED" and paths.resume_completed.exists():
            marker, marker_sha = validate_completion_marker(
                paths, launch, resume_review, contract,
            )
        review_status = ("UPSTREAM_COMPLETE_READY_NOT_LAUNCHED" if marker is not None
                         else "READY_TO_WAIT_NOT_LAUNCHED" if state == "ALIVE"
                         else "BLOCKED_UPSTREAM_EXITED_WITHOUT_MARKER")
        review_record = {
            "schema": "serial-run3-to-seg-run4-review-v1",
            "status": review_status,
            "execute_requested": bool(execute),
            "training_started": False,
            "reviewed_at_utc": _utc_now(),
            "experiment_root": str(paths.experiment_root),
            "run3_resume_pid": RUN3_RESUME_PID,
            "run3_process_state": state,
            "run3_completion_marker": str(paths.resume_completed),
            "run3_completion_marker_sha256": marker_sha,
            "ledger_sha256": ledger_sha,
            "ledger_runs": len(ledger["runs"]),
            "full_training_limit": ledger["full_training_limit"],
            "qat_limit": ledger["qat_limit"],
            "run4_output_absent": not paths.run4_output.exists(),
            "frozen_segmentation": static,
            "wait_limit_seconds": max_wait_seconds,
            "poll_seconds": poll_seconds,
            "automatic_retry": False,
            "quality_status": "NOT_YET_EVALUATED",
        }
        _atomic_json(paths.run4_record/"serial_review.json", review_record)
        if not execute:
            return review_record
        if state == "EXITED" and marker is None:
            raise SerialQueueError("run-3 process already exited without its completion marker")
        if (paths.run4_record/"launch.json").exists() or (paths.run4_record/"status.json").exists():
            raise SerialQueueError("run-4 already has launch/status records; automatic retry is forbidden")
        marker, marker_sha = wait_for_run3(
            paths, launch, resume_review, expected_resume_command,
            stop_event=stop_event, max_wait_seconds=max_wait_seconds,
            poll_seconds=poll_seconds, probe=probe,
            monotonic=monotonic, sleep=sleep, contract=contract,
        )
        if stop_event.is_set():
            raise SerialQueueCancelled("queue cancelled before run-4 launch")

        # Recheck every mutable dependency after the potentially long wait.
        validate_frozen_segmentation(paths, contract)
        validate_resume_records(paths, contract)
        if sha256_file(paths.ledger) != ledger_sha:
            raise SerialQueueError("training ledger changed while waiting; refusing launch")
        ledger = validate_ledger(paths)
        if probe(RUN3_RESUME_PID, expected_resume_command) != "EXITED":
            raise SerialQueueError("run-3 resume PID became active again")
        validate_completion_marker(paths, launch, resume_review, contract)
        command = segmentation_command(paths, contract)
        config_home = paths.run4_record/"ultralytics_config"
        child_environment_overrides = {
            "CUDA_VISIBLE_DEVICES": "0",
            "OMP_NUM_THREADS": "8",
            "MKL_NUM_THREADS": "8",
            "OPENBLAS_NUM_THREADS": "8",
            "YOLO_CONFIG_DIR": str(config_home),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        launch_record = {
            "schema": "serial-yolo11n-seg-launch-v1",
            "status": "DEPENDENCY_VERIFIED_LAUNCHING",
            "logical_training_run": 4,
            "command": command,
            "shell": False,
            "cwd": str(paths.segmentation_package),
            "output": str(paths.run4_output),
            "dependency_run": 3,
            "dependency_marker": str(paths.resume_completed),
            "dependency_marker_sha256": marker_sha,
            "dataset_manifest_sha256": contract.dataset_manifest_sha256,
            "source_checkpoint_sha256": contract.source_checkpoint_sha256,
            "frozen_checksum_file_sha256": contract.frozen_checksum_file_sha256,
            "child_environment_overrides": child_environment_overrides,
            "quality_status": "NOT_YET_EVALUATED",
            "automatic_retry": False,
            "created_at_utc": _utc_now(),
        }
        _atomic_json(paths.run4_record/"launch.json", launch_record)
        ledger = _updated_ledger_for_launch(
            ledger, paths, command, marker_sha, contract,
        )
        _atomic_json(paths.ledger, ledger)
        if stop_event.is_set():
            status = {
                "status": "CANCELLED_BEFORE_PROCESS_START", "exit_code": None,
                "quality_status": "NOT_YET_EVALUATED", "automatic_retry": False,
                "recorded_at_utc": _utc_now(),
            }
            _atomic_json(paths.run4_record/"status.json", status)
            _set_run4_ledger_status(paths, status["status"],
                                    quality_gate="NOT_YET_EVALUATED")
            return status

        stdout_path = paths.run4_record/"stdout.log"
        config_home.mkdir(parents=True, exist_ok=True)
        child = None
        sent_signals = ()
        child_environment = dict(os.environ)
        child_environment.update(child_environment_overrides)
        try:
            with stdout_path.open("ab", buffering=0) as stdout:
                child = popen_factory(
                    command, cwd=paths.segmentation_package, stdout=stdout,
                    stderr=subprocess.STDOUT, start_new_session=True, shell=False,
                    env=child_environment,
                )
                started_at = _utc_now()
                launch_record.update({
                    "status": "RUNNING", "pid": child.pid,
                    "started_at_utc": started_at,
                })
                _atomic_json(paths.run4_record/"launch.json", launch_record)
                _set_run4_ledger_status(
                    paths, "RUNNING", pid=child.pid, started_at_utc=started_at,
                    quality_gate="NOT_YET_EVALUATED",
                )
                while child.poll() is None:
                    if stop_event.is_set():
                        _, sent_signals = stop_child_process(
                            child, interrupt_grace_seconds=interrupt_grace_seconds,
                            term_grace_seconds=term_grace_seconds,
                            kill_group=kill_group, monotonic=monotonic, sleep=sleep,
                        )
                        break
                    sleep(1.0)
                exit_code = child.wait()
        except (OSError, SerialQueueError) as error:
            exit_code = None
            if child is not None and child.poll() is None:
                try:
                    exit_code, sent_signals = stop_child_process(
                        child, interrupt_grace_seconds=interrupt_grace_seconds,
                        term_grace_seconds=term_grace_seconds,
                        kill_group=kill_group, monotonic=monotonic, sleep=sleep,
                    )
                except Exception as stop_error:  # preserve both lifecycle failures
                    sent_signals = tuple(sent_signals)+(f"STOP_ERROR:{type(stop_error).__name__}",)
            if child is not None and child.poll() is None:
                # A started training process may never outlive a bookkeeping
                # failure.  This direct fallback is secondary to terminating
                # the complete helper-owned process group above.
                try:
                    kill_group(child.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
                    sent_signals = tuple(sent_signals)+("SIGKILL_FALLBACK",)
                except ProcessLookupError:
                    pass
                if child.poll() is None:
                    child.kill()
                exit_code = child.wait()
            status = {
                "status": "LAUNCH_FAILED_NO_RETRY", "exit_code": exit_code,
                "error": f"{type(error).__name__}: {error}",
                "spawned_pid": None if child is None else child.pid,
                "signals_sent": list(sent_signals),
                "quality_status": "NOT_YET_EVALUATED", "automatic_retry": False,
                "recorded_at_utc": _utc_now(),
            }
            _atomic_json(paths.run4_record/"status.json", status)
            _set_run4_ledger_status(paths, status["status"],
                                    quality_gate="NOT_YET_EVALUATED")
            return status

        if stop_event.is_set():
            final_status = "CANCELLED_CHECKPOINT_PRESERVED_NO_RETRY"
        elif exit_code == 0:
            final_status = "TRAINING_CALL_RETURNED"
        else:
            final_status = "FAILED_NO_RETRY"
        status = {
            "schema": "serial-yolo11n-seg-status-v1",
            "status": final_status,
            "exit_code": exit_code,
            "signals_sent": list(sent_signals),
            "quality_status": "NOT_YET_EVALUATED",
            "automatic_retry": False,
            "recorded_at_utc": _utc_now(),
        }
        _atomic_json(paths.run4_record/"status.json", status)
        _set_run4_ledger_status(
            paths, final_status, exit_code=exit_code,
            signals_sent=list(sent_signals), quality_gate="NOT_YET_EVALUATED",
            finished_at_utc=status["recorded_at_utc"], automatic_retry=False,
        )
        return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path,
                        default=DEFAULT_EXPERIMENT_ROOT)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-wait-seconds", type=float,
                        default=RUN3_REMAINING_SECONDS)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    args = parser.parse_args(argv)
    paths = SerialPaths.from_experiment_root(args.experiment_root)
    stopped = threading.Event()

    def request_stop(_signum, _frame):
        stopped.set()

    previous = {}
    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            previous[sig] = signal.signal(sig, request_stop)
    try:
        result = run_serial_queue(
            paths, execute=args.execute, stop_event=stopped,
            max_wait_seconds=args.max_wait_seconds,
            poll_seconds=args.poll_seconds,
        )
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return 0 if result.get("status") not in {
            "FAILED_NO_RETRY", "LAUNCH_FAILED_NO_RETRY",
            "CANCELLED_BEFORE_PROCESS_START",
            "CANCELLED_CHECKPOINT_PRESERVED_NO_RETRY",
        } else 2
    except SerialQueueCancelled as error:
        record = {
            "status": "QUEUE_CANCELLED_NO_LAUNCH", "error": str(error),
            "quality_status": "NOT_YET_EVALUATED", "automatic_retry": False,
            "recorded_at_utc": _utc_now(),
        }
        try:
            _record_helper_event(paths, record)
        except (OSError, SerialQueueError) as record_error:
            record["event_record_error"] = (
                f"{type(record_error).__name__}: {record_error}"
            )
        print(json.dumps(record, indent=2, sort_keys=True), flush=True)
        return 130
    except (SerialQueueError, ValueError, OSError) as error:
        record = {
            "status": "BLOCKED_NO_LAUNCH", "error": str(error),
            "quality_status": "NOT_YET_EVALUATED", "automatic_retry": False,
            "recorded_at_utc": _utc_now(),
        }
        try:
            _record_helper_event(paths, record)
        except (OSError, SerialQueueError) as record_error:
            record["event_record_error"] = (
                f"{type(record_error).__name__}: {record_error}"
            )
        print(json.dumps(record, indent=2, sort_keys=True), flush=True)
        return 2
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
