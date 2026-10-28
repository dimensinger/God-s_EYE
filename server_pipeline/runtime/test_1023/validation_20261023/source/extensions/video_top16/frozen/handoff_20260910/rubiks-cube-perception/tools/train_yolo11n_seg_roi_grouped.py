#!/usr/bin/env python3
"""Review or launch the single bounded YOLO11n-seg ROI fine-tune.

The default is review-only.  ``--execute`` is required to call Ultralytics,
and both the frozen dataset manifest and original custom checkpoint must match
operator-supplied SHA256 values.  This script never installs a package and
disables Ultralytics auto-install before import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.ultralytics_training_guard import (
    attach_bounded_training_guard,
    sanitize_ultralytics_train_args,
)


DATASET_SCHEMA = "yolo11n-seg-roi-grouped-dataset-v1"
EXPERIMENT_ROOT = Path("/home/AI_code/GodsEye_v1/figures/cube_cpu_20260911")
EXPECTED_ULTRALYTICS_VERSION = "8.4.37"
EXPECTED_ULTRALYTICS_SOURCE_SHA256 = {
    "engine.model": "b4a798faae21c390bc1fe24080127ce435cb13e528595082fe79485f99ec53a3",
    "engine.trainer": "fca3bc84a682dac15d64c2d813d2520eaf5aef631983a30a93610c9515789b2b",
    "utils.ops": "96cf96b815d141dcb4e618e2d6b0a4552c2a982c3d89461de34d7d63abef32b9",
}
CONTROL_FIELDS = {
    "model_sha256",
    "development_roi_data",
    "development_full_data",
    "gpu_hour_budget",
}
GEOMETRIC_AUGMENTATIONS = (
    "degrees",
    "translate",
    "scale",
    "shear",
    "perspective",
    "flipud",
    "fliplr",
    "mosaic",
    "mixup",
    "cutmix",
    "copy_paste",
    "multi_scale",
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


def under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def count_nonempty_lines(path: Path) -> int:
    return sum(bool(line.strip()) for line in path.read_text(encoding="utf-8").splitlines())


def verify_image_list(dataset_root: Path, list_path: Path) -> int:
    count = 0
    for line_number, line in enumerate(list_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        relative = line.strip()
        if not relative.startswith("./images/"):
            raise ValueError(f"{list_path}:{line_number}: path must start with ./images/")
        image = (dataset_root / relative[2:]).resolve()
        if not under(image, dataset_root) or not image.is_file():
            raise ValueError(f"{list_path}:{line_number}: image is missing or escapes dataset root")
        relative_image = image.relative_to(dataset_root.resolve())
        if not relative_image.parts or relative_image.parts[0] != "images":
            raise ValueError(f"{list_path}:{line_number}: invalid image path")
        label = dataset_root.resolve() / Path("labels", *relative_image.parts[1:]).with_suffix(".txt")
        if not label.is_file() or not label.read_text(encoding="utf-8").strip():
            raise ValueError(f"{list_path}:{line_number}: non-empty segmentation label is missing")
        count += 1
    return count


def verify_artifact_manifest(dataset_root: Path, manifest_path: Path) -> dict[str, Any]:
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    if value.get("schema") != "yolo11n-seg-roi-artifact-manifest-v1":
        raise ValueError("unexpected artifact manifest schema")
    entries = value.get("files")
    if not isinstance(entries, list) or len(entries) != int(value.get("file_count", -1)):
        raise ValueError("artifact manifest file count is inconsistent")
    listed: set[str] = set()
    inode_hashes: dict[tuple[int, int, int], str] = {}
    for entry in entries:
        relative = str(entry.get("path", ""))
        relative_path = Path(relative)
        if not relative or relative_path.is_absolute() or ".." in relative_path.parts or relative in listed:
            raise ValueError(f"unsafe or duplicate artifact path: {relative}")
        listed.add(relative)
        path = (dataset_root / relative_path).resolve()
        if not under(path, dataset_root) or not path.is_file():
            raise ValueError(f"frozen artifact is missing: {relative}")
        stat = path.stat()
        if stat.st_size != int(entry.get("size_bytes", -1)):
            raise ValueError(f"frozen artifact size changed: {relative}")
        inode_key = (int(stat.st_dev), int(stat.st_ino), int(stat.st_size))
        digest = inode_hashes.get(inode_key)
        if digest is None:
            digest = sha256_file(path)
            inode_hashes[inode_key] = digest
        if digest != str(entry.get("sha256", "")).lower():
            raise ValueError(f"frozen artifact SHA changed: {relative}")
    excluded = {"artifact_manifest.json", "READY_NOT_TRAINED.json"}
    actual = {
        path.relative_to(dataset_root).as_posix()
        for path in dataset_root.rglob("*")
        if path.is_file() and path.relative_to(dataset_root).as_posix() not in excluded
    }
    if actual != listed:
        missing = sorted(listed - actual)[:5]
        extra = sorted(actual - listed)[:5]
        raise ValueError(f"artifact inventory differs from disk: missing={missing}, extra={extra}")
    return {
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "files_verified": len(entries),
        "unique_storage_objects_hashed": len(inode_hashes),
    }


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return json_safe(value.item())
        except (TypeError, ValueError, RuntimeError):
            pass
    return str(value)


def validate_config(config: Mapping[str, Any], config_path: Path) -> dict[str, Path]:
    if config.get("task") != "segment":
        raise ValueError("only the bounded segmentation fine-tune is allowed")
    if int(config.get("epochs", 0)) not in range(1, 61):
        raise ValueError("epochs must be within 1..60")
    if int(config.get("patience", -1)) != 15:
        raise ValueError("patience must remain 15")
    if str(config.get("device")) != "0":
        raise ValueError("training must use exactly GPU 0")
    if int(config.get("imgsz", 0)) != 256:
        raise ValueError("this comparison is fixed at imgsz=256")
    if config.get("pretrained") not in (False, "false", "False", 0):
        raise ValueError("pretrained must be false; the wrapper already loaded the custom checkpoint")
    if config.get("resume") not in (False, "false", "False", 0):
        raise ValueError("resume must be false for the one fresh comparison")
    if config.get("exist_ok") not in (False, "false", "False", 0):
        raise ValueError("exist_ok must be false so an earlier run cannot be overwritten")
    budget = float(config.get("gpu_hour_budget", 0.0))
    train_time = float(config.get("training_hours_limit", 0.0))
    if config.get("time") not in (None, False):
        raise ValueError("do not pass Ultralytics time: it rewrites epochs and the cosine schedule")
    if not 0 < train_time <= 10.0 or budget != 12.0 or train_time >= budget:
        raise ValueError("training time must reserve at least two hours inside the 12 GPU-hour budget")
    for name in GEOMETRIC_AUGMENTATIONS:
        if float(config.get(name, 0.0)) != 0.0:
            raise ValueError(f"geometric augmentation must remain disabled: {name}")
    paths = {
        name: resolve_config_path(str(config[name]), config_path).resolve()
        for name in ("model", "data", "development_roi_data", "development_full_data")
    }
    project = Path(str(config["project"])).resolve()
    run_dir = project / str(config["name"])
    if not under(project, EXPERIMENT_ROOT):
        raise ValueError(f"new remote outputs must remain under {EXPERIMENT_ROOT}")
    if run_dir.exists():
        raise ValueError(f"run output already exists: {run_dir}")
    paths["project"] = project
    paths["run_dir"] = run_dir
    return paths


def dataset_review(
    paths: Mapping[str, Path],
    expected_dataset_sha256: str,
) -> dict[str, Any]:
    data_yaml = paths["data"]
    dataset_root = data_yaml.parent
    manifest_path = dataset_root / "dataset_manifest.json"
    artifact_manifest_path = dataset_root / "artifact_manifest.json"
    ready_path = dataset_root / "READY_NOT_TRAINED.json"
    required = (
        data_yaml,
        paths["development_roi_data"],
        paths["development_full_data"],
        manifest_path,
        artifact_manifest_path,
        ready_path,
        dataset_root / "train.txt",
        dataset_root / "development_roi.txt",
        dataset_root / "development_full.txt",
        dataset_root / "source_inventory.jsonl",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError(f"frozen dataset files are missing: {missing}")
    actual_sha = sha256_file(manifest_path)
    if actual_sha.lower() != expected_dataset_sha256.lower():
        raise ValueError(f"dataset manifest SHA mismatch: {actual_sha}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != DATASET_SCHEMA:
        raise ValueError(f"unexpected dataset schema: {manifest.get('schema')}")
    ready = json.loads(ready_path.read_text(encoding="utf-8"))
    if ready.get("dataset_manifest_sha256") != actual_sha:
        raise ValueError("READY marker does not name the frozen dataset manifest")
    actual_artifact_sha = sha256_file(artifact_manifest_path)
    if ready.get("artifact_manifest_sha256") != actual_artifact_sha:
        raise ValueError("READY marker does not name the frozen artifact manifest")
    artifact_review = verify_artifact_manifest(dataset_root, artifact_manifest_path)
    lists = manifest.get("lists") or {}
    expected = {
        "train.txt": int(lists.get("train_total_lines", -1)),
        "development_roi.txt": int(lists.get("development_roi_lines", -1)),
        "development_full.txt": int(lists.get("development_full_lines", -1)),
    }
    actual: dict[str, int] = {}
    for name, expected_count in expected.items():
        list_path = dataset_root / name
        if count_nonempty_lines(list_path) != expected_count:
            raise ValueError(f"{name}: list count differs from dataset manifest")
        actual[name] = verify_image_list(dataset_root, list_path)
        if actual[name] != expected_count:
            raise ValueError(f"{name}: verified path count differs from dataset manifest")
    if lists.get("training_roi_fraction") != 0.8 or lists.get("training_full_fraction") != 0.2:
        raise ValueError("training view mixture must remain exactly 80% ROI / 20% full")
    mask_contract = manifest.get("mask_contract") or {}
    if int(mask_contract.get("serialized_vertices_per_polygon", -1)) != 1000:
        raise ValueError("every mask polygon must use the frozen 1000-point no-interpolation encoding")
    inventory = [
        json.loads(line)
        for line in (dataset_root / "source_inventory.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(inventory) != 2607:
        raise ValueError(f"source inventory must contain 2607 records, found {len(inventory)}")
    train_videos = {item["video_id"] for item in inventory if item["split"] == "train"}
    development_videos = {item["video_id"] for item in inventory if item["split"] == "development"}
    if train_videos & development_videos:
        raise ValueError("source inventory has train/development video leakage")
    if any(
        item["mask"]["full_roundtrip_difference_px"]
        or item["mask"]["roi_roundtrip_difference_px"]
        for item in inventory
    ):
        raise ValueError("source inventory contains a polygon raster roundtrip mismatch")
    return {
        "root": str(dataset_root),
        "manifest": str(manifest_path),
        "manifest_sha256": actual_sha,
        "artifact_integrity": artifact_review,
        "verified_list_counts": actual,
        "source_records": len(inventory),
        "train_videos": len(train_videos),
        "development_videos": len(development_videos),
        "video_overlap": [],
        "mask_roundtrip_difference_px": 0,
        "view_mixture": {
            "roi": lists["training_roi_fraction"],
            "full": lists["training_full_fraction"],
        },
    }


def validation_report(model: Any, data: Path, run_dir: Path, name: str, config: Mapping[str, Any]) -> dict[str, Any]:
    started = perf_counter()
    result = model.val(
        data=str(data),
        split="val",
        imgsz=int(config["imgsz"]),
        batch=int(config["batch"]),
        device=str(config["device"]),
        workers=int(config["workers"]),
        plots=True,
        save_json=False,
        project=str(run_dir / "development_reports"),
        name=name,
        exist_ok=False,
        verbose=True,
    )
    return {
        "data": str(data),
        "elapsed_seconds": perf_counter() - started,
        "save_dir": str(getattr(result, "save_dir", run_dir / "development_reports" / name)),
        "results_dict": json_safe(getattr(result, "results_dict", {})),
        "speed": json_safe(getattr(result, "speed", {})),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "yolo11n-seg-roi-grouped-train.yaml",
    )
    parser.add_argument("--dataset-manifest-sha256", required=True)
    parser.add_argument("--source-checkpoint-sha256", required=True)
    parser.add_argument("--review-output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    # These variables are set before importing Ultralytics.  Missing packages
    # fail normally; this wrapper never invokes pip or permits auto-install.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["COMET_MODE"] = "DISABLED"
    ultralytics_config_root = EXPERIMENT_ROOT / "ultralytics_config" / "yolo11n_seg_roi_grouped_v1"
    ultralytics_config_root.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(ultralytics_config_root)

    import yaml

    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        parser.error("training config must be a mapping")
    try:
        paths = validate_config(config, config_path)
        dataset = dataset_review(paths, args.dataset_manifest_sha256)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    checkpoint = paths["model"]
    if not checkpoint.is_file():
        parser.error(f"source custom checkpoint is missing: {checkpoint}")
    actual_checkpoint_sha = sha256_file(checkpoint)
    configured_checkpoint_sha = str(config.get("model_sha256", "")).lower()
    if (
        actual_checkpoint_sha.lower() != args.source_checkpoint_sha256.lower()
        or actual_checkpoint_sha.lower() != configured_checkpoint_sha
    ):
        parser.error(f"source checkpoint SHA mismatch: {actual_checkpoint_sha}")

    from importlib import metadata
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.engine import model as engine_model_module
    from ultralytics.engine import trainer as engine_trainer_module
    from ultralytics.utils import ops as ops_module
    from ultralytics.utils.ops import resample_segments

    ultralytics_version = metadata.version("ultralytics")
    if ultralytics_version != EXPECTED_ULTRALYTICS_VERSION:
        parser.error(
            f"existing yolo_env must remain Ultralytics {EXPECTED_ULTRALYTICS_VERSION}; "
            f"found {ultralytics_version}, and this launcher will not install or upgrade it"
        )
    source_modules = {
        "engine.model": Path(engine_model_module.__file__).resolve(),
        "engine.trainer": Path(engine_trainer_module.__file__).resolve(),
        "utils.ops": Path(ops_module.__file__).resolve(),
    }
    source_hashes = {name: sha256_file(path) for name, path in source_modules.items()}
    if source_hashes != EXPECTED_ULTRALYTICS_SOURCE_SHA256:
        parser.error(
            "Ultralytics 8.4.37 source differs from the audited yolo_env; "
            f"expected {EXPECTED_ULTRALYTICS_SOURCE_SHA256}, found {source_hashes}"
        )

    training_args, training_hours_limit = sanitize_ultralytics_train_args(
        config,
        hours_limit_key="training_hours_limit",
        drop_keys=tuple(sorted(CONTROL_FIELDS | {"model", "task"})),
        maximum_hours=10.0,
    )
    unsupported = sorted(set(training_args) - set(DEFAULT_CFG_DICT))
    if unsupported:
        parser.error(
            f"the existing yolo_env Ultralytics does not support config keys {unsupported}; "
            "do not install or upgrade automatically"
        )
    resample_probe = np.arange(2000, dtype=np.float32).reshape(1000, 2)
    resample_result = resample_segments([resample_probe.copy()], n=1000)[0]
    if not np.array_equal(resample_result, resample_probe):
        parser.error("Ultralytics changed an already-1000-point segment; polygon topology is not frozen")
    training_args["data"] = str(paths["data"])
    wrapper = YOLO(str(checkpoint), task="segment")
    model = wrapper.model
    names = getattr(model, "names", {})
    if len(names) != 1:
        parser.error(f"source segmentation checkpoint must have one class, found {names}")
    head_type = type(model.model[-1]).__name__
    model_scale = str(getattr(model, "yaml", {}).get("scale", ""))
    if type(model).__name__ != "SegmentationModel" or head_type != "Segment" or model_scale != "n":
        parser.error(
            f"source checkpoint is not the expected YOLO11n segmentation topology: "
            f"model={type(model).__name__}, head={head_type}, scale={model_scale}"
        )
    model_manifest = {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_load_requires_grad_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "trainer_candidate_parameters_before_named_freeze": sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if parameter.dtype.is_floating_point and ".dfl" not in name
        ),
        "class_names": json_safe(names),
        "model_type": type(model).__name__,
        "head_type": head_type,
        "scale": model_scale,
        "initialization": "audited 8.4.37 engine.model passes the already-loaded self.model into trainer.get_model when self.ckpt exists",
        "requires_grad_contract": "checkpoint loader returns eval parameters; audited engine.trainer re-enables non-frozen floating parameters before optimizer creation",
    }
    review = {
        "schema": "yolo11n-seg-roi-grouped-launch-review-v1",
        "status": "READY_NOT_LAUNCHED" if not args.execute else "LAUNCHING",
        "global_training_run_ordinal": 4,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "dataset": dataset,
        "source_checkpoint": {
            "path": str(checkpoint),
            "sha256": actual_checkpoint_sha,
            "size_bytes": checkpoint.stat().st_size,
            "unchanged_input": True,
        },
        "run_directory": str(paths["run_dir"]),
        "model": model_manifest,
        "environment": {
            "python": os.sys.version,
            "torch": torch.__version__,
            "ultralytics": ultralytics_version,
            "ultralytics_source_sha256": source_hashes,
            "1000_point_segment_resampling_probe": "UNCHANGED",
            "auto_install": False,
            "requested_environment": "/home/AI_code/miniconda3/envs/yolo_env/bin/python",
        },
        "bounds": {
            "epochs": int(config["epochs"]),
            "patience": int(config["patience"]),
            "train_time_limit_hours": training_hours_limit,
            "total_gpu_hour_budget": float(config["gpu_hour_budget"]),
            "validation_reserve_hours": float(config["gpu_hour_budget"]) - training_hours_limit,
            "ultralytics_time_argument": training_args["time"],
            "device": str(config["device"]),
            "imgsz": int(config["imgsz"]),
            "geometric_augmentations": {name: float(config.get(name, 0.0)) for name in GEOMETRIC_AUGMENTATIONS},
        },
        "development_reports_required": {
            "oracle_roi": str(paths["development_roi_data"]),
            "full_image": str(paths["development_full_data"]),
        },
        "quality_status": "DEVELOPMENT_MASK_COMPARISON_NOT_BLIND_FACELET_ACCEPTANCE",
    }
    if args.review_output:
        review_output = args.review_output.resolve()
        if not under(review_output, EXPERIMENT_ROOT):
            parser.error(f"review output must remain under {EXPERIMENT_ROOT}")
        review_output.parent.mkdir(parents=True, exist_ok=True)
        review_output.write_text(json.dumps(review, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(review, indent=2, allow_nan=False), flush=True)
    if not args.execute:
        return

    guard = attach_bounded_training_guard(
        wrapper,
        epochs_limit=int(config["epochs"]),
        hours_limit=training_hours_limit,
    )
    started = perf_counter()
    results = wrapper.train(**training_args)
    save_dir = Path(str(getattr(results, "save_dir", paths["run_dir"]))).resolve()
    if save_dir != paths["run_dir"]:
        raise RuntimeError(f"Ultralytics wrote to an unexpected run directory: {save_dir}")
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError(f"training returned without best.pt: {best}")
    trained = YOLO(str(best), task="segment")
    development = {
        "oracle_roi": validation_report(
            trained, paths["development_roi_data"], save_dir, "oracle_roi", config
        ),
        "full_image": validation_report(
            trained, paths["development_full_data"], save_dir, "full_image", config
        ),
    }
    elapsed_hours = (perf_counter() - started) / 3600.0
    final = {
        **review,
        "status": "TRAINING_AND_SEPARATE_DEVELOPMENT_REPORTS_RETURNED",
        "elapsed_gpu_wall_hours": elapsed_hours,
        "gpu_hour_budget_exceeded": elapsed_hours > float(config["gpu_hour_budget"]),
        "training_guard": guard.to_dict(),
        "best_checkpoint": {
            "path": str(best),
            "sha256": sha256_file(best),
            "size_bytes": best.stat().st_size,
        },
        "development": development,
    }
    final_path = save_dir / "bounded_run_manifest.json"
    final_path.write_text(json.dumps(final, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2, allow_nan=False), flush=True)
    if final["gpu_hour_budget_exceeded"]:
        raise RuntimeError("the bounded run exceeded 12 single-GPU wall hours; results are marked non-compliant")


if __name__ == "__main__":
    main()
