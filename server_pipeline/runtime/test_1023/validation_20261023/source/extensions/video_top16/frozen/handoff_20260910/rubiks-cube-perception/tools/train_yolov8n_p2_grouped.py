#!/usr/bin/env python3
"""Review or launch the one bounded YOLOv8n-P2 comparison.

The default is review-only.  Training requires ``--execute`` and an exact hash
of the frozen dataset manifest.  No pretrained checkpoint is loaded or fetched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.ultralytics_training_guard import (  # noqa: E402
    attach_bounded_training_guard,
    sanitize_ultralytics_train_args,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_config_path(value: str, config_path: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    repo_candidate = REPO_ROOT / path
    return repo_candidate if repo_candidate.exists() else config_path.parent / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "yolov8n-p2-grouped-train.yaml")
    parser.add_argument("--dataset-manifest-sha256", required=True)
    parser.add_argument("--review-output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    import yaml

    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        parser.error("training config must be a mapping")
    if config.get("task") != "detect":
        parser.error("only the bounded detection comparison is allowed")
    if int(config.get("epochs", 0)) not in range(1, 121):
        parser.error("epochs must be within 1..120")
    if not 0 < float(config.get("time", 0)) <= 12:
        parser.error("time must be a positive limit no greater than 12 hours")
    if str(config.get("device")) != "0":
        parser.error("the comparison must use exactly one GPU: device 0")
    if config.get("pretrained") not in (False, "false", "False", 0):
        parser.error("pretrained must be false; no implicit download/load is allowed")
    if float(config.get("fliplr", -1)) != 0 or float(config.get("flipud", -1)) != 0:
        parser.error("cube semantics require both flips disabled")
    if config.get("amp") not in (False, "false", "False", 0):
        parser.error("amp must be false to prevent implicit AMP check model downloads")
    if float(config.get("copy_paste", -1)) != 0:
        parser.error("copy_paste must be zero to preserve cube handedness")
    data_yaml = resolve_config_path(str(config["data"]), config_path).resolve()
    model_yaml = resolve_config_path(str(config["model"]), config_path).resolve()
    dataset_root = data_yaml.parent
    dataset_manifest = dataset_root / "dataset_manifest.json"
    dataset_artifact_manifest = dataset_root / "artifact_manifest.json"
    if not all(path.is_file() for path in (data_yaml, model_yaml, dataset_manifest, dataset_artifact_manifest,
                                            dataset_root / "train.txt", dataset_root / "development.txt")):
        parser.error("model config or frozen dataset files are missing")
    actual_dataset_sha = sha256_file(dataset_manifest)
    if actual_dataset_sha.lower() != args.dataset_manifest_sha256.lower():
        parser.error(f"dataset manifest SHA mismatch: {actual_dataset_sha}")
    dataset = json.loads(dataset_manifest.read_text(encoding="utf-8"))
    if dataset.get("schema") != "yolo-point-grouped-dataset-v1":
        parser.error("unexpected dataset schema")
    lists = dataset.get("lists") or {}
    actual_train_lines = sum(1 for line in (dataset_root / "train.txt").read_text(encoding="utf-8").splitlines() if line)
    actual_development_lines = sum(1 for line in (dataset_root / "development.txt").read_text(encoding="utf-8").splitlines() if line)
    if actual_train_lines != lists.get("train_total_lines") or actual_development_lines != lists.get("development_total_lines"):
        parser.error("dataset list counts differ from the frozen manifest")
    frozen_files = {
        entry["path"]: entry["sha256"]
        for entry in json.loads(dataset_artifact_manifest.read_text(encoding="utf-8")).get("files", [])
    }
    actual_list_hashes = {
        name: sha256_file(dataset_root / name) for name in ("train.txt", "development.txt")
    }
    for name, actual_hash in actual_list_hashes.items():
        if frozen_files.get(name) != actual_hash:
            parser.error(f"{name} content SHA differs from frozen artifact manifest")
    run_dir = Path(str(config["project"])) / str(config["name"])
    if run_dir.exists():
        parser.error(f"run output already exists: {run_dir}")
    # Keep Ultralytics state in this experiment tree rather than relying on a
    # home-directory fallback with unknown permissions.
    config_home = dataset_root.parent / "ultralytics_config"
    config_home.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_home)
    from ultralytics import YOLO

    model = YOLO(str(model_yaml), task="detect").model
    model_manifest = {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "stride": [float(value) for value in model.stride],
        "initialization": "random; no COCO or custom v8n checkpoint loaded",
    }
    review = {
        "schema": "yolov8n-p2-grouped-launch-review-v1",
        "status": "READY_NOT_LAUNCHED" if not args.execute else "LAUNCHING",
        "global_training_run_ordinal": 3,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "model_yaml": str(model_yaml),
        "model_yaml_sha256": sha256_file(model_yaml),
        "data_yaml": str(data_yaml),
        "dataset_manifest": str(dataset_manifest),
        "dataset_manifest_sha256": actual_dataset_sha,
        "train_lines": actual_train_lines,
        "development_lines": actual_development_lines,
        "list_sha256": actual_list_hashes,
        "run_directory": str(run_dir),
        "model": model_manifest,
        "bounds": {
            "epochs": int(config["epochs"]),
            "time_hours": float(config["time"]),
            "time_enforcement": "local time.monotonic callbacks plus external watchdog",
            "ultralytics_time_argument": None,
            "device": str(config["device"]),
            "pretrained": False,
            "amp": False,
            "fliplr": float(config["fliplr"]),
            "flipud": float(config["flipud"]),
            "copy_paste": float(config["copy_paste"]),
        },
        "quality_status": "DEVELOPMENT_COMPARISON_NOT_BLIND_FACELET_ACCEPTANCE",
    }
    if args.review_output:
        args.review_output.parent.mkdir(parents=True, exist_ok=True)
        args.review_output.write_text(json.dumps(review, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(review, indent=2, allow_nan=False), flush=True)
    if not args.execute:
        return
    # Recreate the wrapper so training begins from the same randomly initialized
    # topology inspected above; no .pt path is ever supplied.
    wrapper = YOLO(str(model_yaml), task="detect")
    train_args, hours_limit = sanitize_ultralytics_train_args(config)
    train_args.pop("model", None)
    train_args.pop("task", None)
    train_args["data"] = str(data_yaml)
    guard = attach_bounded_training_guard(
        wrapper,
        epochs_limit=int(config["epochs"]),
        hours_limit=hours_limit,
    )
    results = wrapper.train(**train_args)
    final = {
        **review,
        "status": "TRAINING_CALL_RETURNED",
        "save_dir": str(getattr(results, "save_dir", run_dir)),
        "bounded_guard": guard.to_dict(),
    }
    final_path = Path(str(getattr(results, "save_dir", run_dir))) / "bounded_run_manifest.json"
    final_path.write_text(json.dumps(final, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
