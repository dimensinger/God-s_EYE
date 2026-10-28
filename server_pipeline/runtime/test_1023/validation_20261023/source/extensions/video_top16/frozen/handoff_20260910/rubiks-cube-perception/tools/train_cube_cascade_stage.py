#!/usr/bin/env python3
"""Review or train one frozen real-image cube cascade component.

Review is the default. Execute binds both data manifests and the source weights
by SHA256, and uses an explicit trainer to retain the audited initialization.
No packages or weights are downloaded. A separate supervisor must enforce the
12-hour process limit; the existing monotonic guard limits training to 10 hours.
Component development metrics never imply facelet IoU acceptance.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from tools.ultralytics_training_guard import attach_bounded_training_guard

EXPECTED_VERSION = "8.4.37"
EXPECTED_SOURCE_HASHES = {
    "engine.model": "b4a798faae21c390bc1fe24080127ce435cb13e528595082fe79485f99ec53a3",
    "engine.trainer": "fca3bc84a682dac15d64c2d813d2520eaf5aef631983a30a93610c9515789b2b",
    "utils.ops": "96cf96b815d141dcb4e618e2d6b0a4552c2a982c3d89461de34d7d63abef32b9",
}
EXPECTED_NAMES = {
    "locator": {0: "cube"}, "points": {0: "center", 1: "vertex"},
    "segmentation": {0: "cube"},
}
EXPECTED_SIZE = {"locator": 320, "points": 256, "segmentation": 256}
EXPECTED_NANO_SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
# Dictionary direction is destination P2 layer -> source standard v8 layer.
# The new P2 branch and the new detection head are deliberately not mapped.
P2_DESTINATION_TO_SOURCE = {**{i: i for i in range(16)}, 22: 16, 24: 18, 25: 19, 27: 21}
GEOMETRY_KEYS = ("degrees", "translate", "scale", "shear", "perspective", "flipud", "fliplr",
                 "mosaic", "mixup", "cutmix", "copy_paste", "multi_scale")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if hasattr(value, "item"):
        return json_safe(value.item())
    return str(value)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def safe_file(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe dataset path: {relative}")
    resolved = (root / path).resolve()
    if not under(resolved, root) or not resolved.is_file():
        raise ValueError(f"missing or escaped dataset file: {relative}")
    return resolved


def normalized_names(value: Any) -> dict[int, str]:
    if isinstance(value, list):
        return dict(enumerate(value))
    return {int(k): str(v) for k, v in value.items()}


def load_stage_config(path: Path, stage: str) -> tuple[dict, dict, dict]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") != "cube-cascade-training-config-v1" or config.get("ultralytics_version") != EXPECTED_VERSION:
        raise ValueError("unexpected training config schema or Ultralytics version")
    stage_config = config["stages"][stage]
    if normalized_names(stage_config["names"]) != EXPECTED_NAMES[stage] or stage_config["imgsz"] != EXPECTED_SIZE[stage]:
        raise ValueError("stage classes or input size differs from the frozen cascade")
    args = {**config["common"], **{k: v for k, v in stage_config.items() if k not in {"names", "architecture"}}}
    maximum_epochs = 100 if stage == "points" else 60
    if not 1 <= int(args["epochs"]) <= maximum_epochs or not 0 < float(config["training_hours_limit"]) <= 10:
        raise ValueError("training bounds exceeded")
    if config.get("external_timeout_hours") != 12:
        raise ValueError("external watchdog must remain 12 hours")
    for key in GEOMETRY_KEYS:
        if float(args.get(key, -1)) != 0:
            raise ValueError(f"geometric augmentation must remain disabled: {key}")
    for key in ("amp", "pretrained", "resume", "cache"):
        if args.get(key) is not False:
            raise ValueError(f"{key} must be false")
    if str(args["device"]) not in {"0", "1"} or args["batch"] != 64 or args["workers"] != 4:
        raise ValueError("stage must use one GPU, batch 64 and four loader workers")
    if stage == "segmentation" and not 0.0001 <= args["lr0"] <= 0.0003:
        raise ValueError("segmentation fine-tune lr0 must remain in 1e-4..3e-4")
    args["time"] = None
    return config, stage_config, args


def verify_artifacts(root: Path, manifest: Path, expected_sha: str | None) -> dict:
    actual_sha = sha256_file(manifest)
    if expected_sha and actual_sha != expected_sha.lower():
        raise ValueError("artifact manifest SHA256 mismatch")
    content = json.loads(manifest.read_text(encoding="utf-8"))
    entries = content.get("files", [])
    if not entries or ("file_count" in content and content["file_count"] != len(entries)):
        raise ValueError("artifact manifest is empty or has an inconsistent count")
    seen: set[str] = set()
    storage_hashes: dict[tuple[int, int, int], str] = {}
    for item in entries:
        relative = item["path"]
        if relative in seen:
            raise ValueError(f"duplicate artifact path: {relative}")
        seen.add(relative)
        path = safe_file(root, relative)
        stat = path.stat()
        if stat.st_size != item["size_bytes"]:
            raise ValueError(f"artifact size changed: {relative}")
        key = (stat.st_dev, stat.st_ino, stat.st_size)
        digest = storage_hashes.get(key)
        if digest is None:
            digest = sha256_file(path)
            storage_hashes[key] = digest
        if digest != item["sha256"]:
            raise ValueError(f"artifact SHA changed: {relative}")
    return {"sha256": actual_sha, "files_verified": len(seen), "paths": seen}


def verify_label(path: Path, stage: str) -> Counter:
    classes: Counter = Counter()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = [float(token) for token in line.split()]
        if not all(math.isfinite(v) for v in values) or values[0] != int(values[0]):
            raise ValueError(f"nonfinite coordinates or invalid class at {path}:{number}")
        class_id = int(values[0])
        if class_id not in EXPECTED_NAMES[stage]:
            raise ValueError(f"unexpected class at {path}:{number}")
        coordinates = values[1:]
        if not all(0 <= v <= 1 for v in coordinates):
            raise ValueError(f"coordinates outside normalized image at {path}:{number}")
        if stage == "segmentation":
            if len(coordinates) < 6 or len(coordinates) % 2:
                raise ValueError(f"invalid segmentation polygon at {path}:{number}")
        elif len(coordinates) != 4 or min(coordinates[2:]) <= 0:
            raise ValueError(f"invalid detection box at {path}:{number}")
        classes[class_id] += 1
    return classes


def verify_dataset(root: Path, stage: str, expected_manifest_sha: str | None,
                   expected_artifact_sha: str | None) -> dict:
    import yaml
    manifest_path = root / "dataset_manifest.json"
    manifest_sha = sha256_file(manifest_path)
    if expected_manifest_sha and manifest_sha != expected_manifest_sha.lower():
        raise ValueError("dataset manifest SHA256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "cube-cascade-dataset-v1":
        raise ValueError("unexpected cascade dataset schema")
    train_groups = manifest["split_groups"]["train"]
    val_groups = manifest["split_groups"]["development"]
    if not train_groups or not val_groups or set(train_groups) & set(val_groups):
        raise ValueError("video groups are missing or overlap between train and development")
    if len(set(train_groups)) != len(train_groups) or len(set(val_groups)) != len(val_groups):
        raise ValueError("duplicate split group")
    specification = manifest["stages"][stage]
    if normalized_names(specification["names"]) != EXPECTED_NAMES[stage] or specification["imgsz"] != EXPECTED_SIZE[stage]:
        raise ValueError("dataset stage classes or size differs from training")
    artifacts = verify_artifacts(root, root / "artifact_manifest.json", expected_artifact_sha)
    yaml_path = safe_file(root, stage + ".yaml")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if normalized_names(data["names"]) != EXPECTED_NAMES[stage] or Path(data["path"]).resolve() != root:
        raise ValueError("dataset YAML names or root differs from manifest")
    if "download" in data:
        raise ValueError("dataset YAML must not contain download commands")
    counts = {}
    split_images = {}
    used_paths = {"dataset_manifest.json", stage + ".yaml"}
    for split, yaml_key in (("train", "train"), ("development", "val")):
        relative = specification[yaml_key]
        if data[yaml_key] != relative:
            raise ValueError("dataset YAML list differs from frozen manifest")
        list_path = safe_file(root, relative)
        used_paths.add(relative)
        image_paths: set[Path] = set()
        classes: Counter = Counter()
        for line in list_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            candidate = Path(line.strip())
            # Ultralytics resolves './' against the list file's directory.
            if not candidate.is_absolute():
                candidate = list_path.parent / candidate
            candidate = candidate.resolve()
            if not under(candidate, root) or not candidate.is_file() or candidate in image_paths:
                raise ValueError(f"missing, duplicate or escaped image in {relative}: {candidate}")
            relative_image = candidate.relative_to(root)
            pieces = list(relative_image.parts)
            if pieces.count("images") != 1:
                raise ValueError("expected one images directory in each image path")
            pieces[pieces.index("images")] = "labels"
            label = safe_file(root, Path(*pieces).with_suffix(".txt").as_posix())
            used_paths.update((relative_image.as_posix(), label.relative_to(root).as_posix()))
            classes.update(verify_label(label, stage))
            image_paths.add(candidate)
        if not image_paths or any(classes[i] <= 0 for i in EXPECTED_NAMES[stage]):
            raise ValueError(f"empty images or missing classes in {stage}/{split}")
        expected_count = specification.get("counts", {}).get(split)
        if expected_count is not None and int(expected_count) != len(image_paths):
            raise ValueError(f"image count differs from manifest in {stage}/{split}")
        split_images[split] = image_paths
        counts[split] = {"images": len(image_paths), "instances_by_class": dict(classes)}
    if split_images["train"] & split_images["development"]:
        raise ValueError("same image path appears in both splits")
    if not used_paths <= artifacts["paths"]:
        raise ValueError(f"training inputs missing from artifact inventory: {sorted(used_paths - artifacts['paths'])[:5]}")
    return {"root": str(root), "schema": manifest["schema"], "manifest_sha256": manifest_sha,
            "artifact_manifest_sha256": artifacts["sha256"], "files_verified": artifacts["files_verified"],
            "counts": counts, "split_groups": manifest["split_groups"], "data_yaml": str(yaml_path),
            "evaluation_scope": "group-disjoint development; existing teacher may have seen these videos"}


def mapped_source_key(destination: str, stage: str) -> str | None:
    if stage != "points":
        return destination
    parts = destination.split(".", 2)
    if len(parts) != 3 or parts[0] != "model" or not parts[1].isdigit():
        return None
    source_layer = P2_DESTINATION_TO_SOURCE.get(int(parts[1]))
    return None if source_layer is None else f"model.{source_layer}.{parts[2]}"


def is_nano_detection_yaml(config: Mapping) -> bool:
    # The official v8 checkpoint predates the newer named-scale YAML schema.
    if config.get("scale") == "n":
        return True
    return (config.get("scale") is None and config.get("depth_multiple") == 0.33
            and config.get("width_multiple") == 0.25)


def state_fingerprint(state: Mapping) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def transfer_initialization(source: Any, target: Any, stage: str) -> dict:
    source_state = source.float().state_dict()
    destination_state = target.float().state_dict()
    transferred = {}
    mapping = {}
    for destination, tensor in destination_state.items():
        source_key = mapped_source_key(destination, stage)
        if source_key in source_state and source_state[source_key].shape == tensor.shape:
            transferred[destination] = source_state[source_key]
            mapping[destination] = source_key
    backbone_keys = [name for name, _ in target.named_parameters()
                     if name.startswith("model.") and int(name.split(".")[1]) < 10]
    missing_backbone = sorted(set(backbone_keys) - set(transferred))
    if missing_backbone:
        raise ValueError(f"pretrained backbone coverage is incomplete: {missing_backbone[:8]}")
    target.load_state_dict(transferred, strict=False)
    actual = target.state_dict()
    import torch
    if not all(torch.equal(actual[k], v) for k, v in transferred.items()):
        raise RuntimeError("weight transfer verification failed")
    return {"source_tensor_count": len(source_state), "target_tensor_count": len(destination_state),
            "transferred_tensor_count": len(transferred),
            "transferred_state_elements": sum(v.numel() for v in transferred.values()),
            "target_state_elements": sum(v.numel() for v in destination_state.values()),
            "backbone_parameter_tensors": len(backbone_keys), "backbone_parameter_coverage": 1.0,
            "destination_to_source": mapping, "initial_state_sha256": state_fingerprint(actual),
            "new_parameters": "new P2 branch and task-specific heads retain deterministic initialization" if stage == "points" else "incompatible class head tensors retain deterministic initialization"}


def export_if_available(best: Path, stage: str, output: Path) -> dict:
    if importlib.util.find_spec("onnx") is None:
        report = {"status": "SKIPPED_MISSING_DEPENDENCY", "missing": ["onnx"],
                  "checkpoint": str(best), "next_step": "export on the notebook using its existing ONNX environment",
                  "automatic_install": False}
    else:
        try:
            from ultralytics import YOLO
            import onnx
            model = YOLO(str(best), task="segment" if stage == "segmentation" else "detect")
            graph_path = Path(model.export(format="onnx", imgsz=EXPECTED_SIZE[stage], batch=1,
                                          dynamic=False, simplify=False, opset=17, nms=False,
                                          device="cpu", half=False)).resolve()
            if not under(graph_path, output):
                raise RuntimeError("ONNX export escaped run directory")
            graph = onnx.load(str(graph_path))
            onnx.checker.check_model(graph)
            report = {"status": "EXPORTED_CHECKED", "path": str(graph_path), "sha256": sha256_file(graph_path),
                      "automatic_install": False, "numerical_runtime_parity": "NOT_EVALUATED"}
        except Exception as error:
            report = {"status": "EXPORT_FAILED_CHECKPOINT_PRESERVED", "error": repr(error), "automatic_install": False}
    write_json(output / "export_manifest.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=tuple(EXPECTED_NAMES))
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--dataset-manifest-sha256")
    parser.add_argument("--artifact-manifest-sha256")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/cube-cascade-train.json")
    parser.add_argument("--review-output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute and not (args.dataset_manifest_sha256 and args.artifact_manifest_sha256):
        parser.error("execute requires both frozen dataset and artifact manifest SHA256 values")
    config, stage_config, train_args = load_stage_config(args.config.resolve(), args.stage)
    root = args.dataset_root.resolve()
    output_root = args.output_root.resolve()
    run = output_root / args.stage
    if run.exists():
        parser.error(f"run directory already exists; choose a fresh output root: {run}")
    model_path = args.model.resolve()
    if not model_path.is_file() or model_path.suffix != ".pt" or sha256_file(model_path) != args.model_sha256.lower():
        parser.error("local source checkpoint is missing, is not .pt, or has a SHA256 mismatch")
    dataset = verify_dataset(root, args.stage, args.dataset_manifest_sha256, args.artifact_manifest_sha256)
    from importlib import metadata
    if metadata.version("ultralytics") != EXPECTED_VERSION:
        parser.error(f"this launcher requires the existing Ultralytics {EXPECTED_VERSION}; do not upgrade automatically")
    config_home = output_root / "ultralytics_config"
    config_home.mkdir(parents=True, exist_ok=True)
    os.environ.update({"YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true", "YOLO_CONFIG_DIR": str(config_home),
                       "WANDB_DISABLED": "true", "COMET_MODE": "DISABLED", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.engine import model as model_module, trainer as trainer_module
    from ultralytics.utils import ops as ops_module
    from ultralytics.utils.torch_utils import init_seeds
    from ultralytics.nn.tasks import DetectionModel
    source_hashes = {"engine.model": sha256_file(Path(model_module.__file__)),
                     "engine.trainer": sha256_file(Path(trainer_module.__file__)),
                     "utils.ops": sha256_file(Path(ops_module.__file__))}
    if source_hashes != EXPECTED_SOURCE_HASHES:
        parser.error("installed Ultralytics sources differ from the audited 8.4.37 environment")
    unknown = set(train_args) - set(DEFAULT_CFG_DICT)
    if unknown:
        parser.error(f"unsupported training arguments: {sorted(unknown)}")
    init_seeds(seed=train_args["seed"], deterministic=True)
    task = stage_config["task"]
    wrapper = YOLO(str(model_path), task=task)
    source = wrapper.model.float()
    head = type(source.model[-1]).__name__
    scale = source.yaml.get("scale")
    if args.stage == "segmentation":
        if type(source).__name__ != "SegmentationModel" or head != "Segment" or scale != "n" or len(source.names) != 1:
            parser.error("segmentation requires the original single-class nano segmentation checkpoint")
        expected_seg_sha = "ebdcebe62555f602829a77fac9e00748e112438f815ee94f0733e5974c8d43e7"
        if args.model_sha256.lower() != expected_seg_sha:
            parser.error("segmentation must start from the recorded custom seg_best_edition3.pt")
        target = deepcopy(source)
        from ultralytics.models.yolo.segment import SegmentationTrainer as BaseTrainer
        import numpy as np
        probe = np.arange(2000, dtype=np.float32).reshape(1000, 2)
        if not np.array_equal(ops_module.resample_segments([probe.copy()], n=1000)[0], probe):
            parser.error("installed segment resampling changes already-1000-point polygons")
    else:
        if args.model_sha256.lower() != EXPECTED_NANO_SHA256:
            parser.error("detection must start from the frozen official nano checkpoint")
        if type(source).__name__ != "DetectionModel" or head != "Detect" or not is_nano_detection_yaml(source.yaml) or list(source.stride.tolist()) != [8, 16, 32]:
            parser.error("detection initialization requires a standard pretrained YOLOv8n checkpoint")
        if len(source.model) != 23:
            parser.error("pretrained detector topology differs from standard YOLOv8")
        if args.stage == "points":
            import yaml
            architecture_path = REPO_ROOT / "configs/yolov8n-p2.yaml"
            architecture = yaml.safe_load(architecture_path.read_text(encoding="utf-8"))
            architecture["scale"] = "n"
            architecture["nc"] = 2
        else:
            architecture = deepcopy(source.yaml)
            architecture["nc"] = 1
        target = DetectionModel(architecture, nc=len(EXPECTED_NAMES[args.stage]), verbose=False)
        from ultralytics.models.yolo.detect import DetectionTrainer as BaseTrainer
    initialization = transfer_initialization(source, target, args.stage)
    target.names = EXPECTED_NAMES[args.stage]
    # The explicit trainer bypasses wrapper.train's version-dependent pretrained
    # handling. It returns exactly the reviewed architecture and seeded weights.
    wrapper.model = target
    wrapper.task = task

    class InitializedTrainer(BaseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if normalized_names(self.data["names"]) != EXPECTED_NAMES[args.stage]:
                raise RuntimeError("trainer data classes differ from the launch review")
            model = deepcopy(target)
            if state_fingerprint(model.state_dict()) != initialization["initial_state_sha256"]:
                raise RuntimeError("trainer model initialization differs from review")
            return model

    review = {"schema": "cube-cascade-stage-launch-v1", "status": "LAUNCHING" if args.execute else "READY_NOT_LAUNCHED",
              "stage": args.stage, "utc": utc_now(), "config_sha256": sha256_file(args.config.resolve()),
              "launcher_sha256": sha256_file(Path(__file__)), "dataset": dataset,
              "source_model": {"path": str(model_path), "sha256": args.model_sha256.lower()},
              "model": {"parameters": sum(p.numel() for p in target.parameters()),
                        "strides": target.stride.tolist(), "names": target.names, "initialization": initialization},
              "run_directory": str(run), "training_args": train_args,
              "environment": {"python": sys.version, "torch": torch.__version__, "ultralytics": EXPECTED_VERSION,
                              "ultralytics_source_sha256": source_hashes, "automatic_install": False},
              "bounds": {"training_hours": config["training_hours_limit"], "external_timeout_hours_required": 12},
              "quality_status": "COMPONENT_DEVELOPMENT_ONLY_NOT_FACELET_OR_CPU_ACCEPTANCE"}
    if args.review_output:
        write_json(args.review_output.resolve(), review)
    print(json.dumps(json_safe(review), indent=2, allow_nan=False), flush=True)
    if not args.execute:
        return
    guard = attach_bounded_training_guard(wrapper, epochs_limit=train_args["epochs"], hours_limit=config["training_hours_limit"])
    started = perf_counter()

    def progress(trainer):
        current = {"schema": "cube-cascade-progress-v1", "stage": args.stage, "status": "RUNNING", "utc": utc_now(),
                   "completed_epochs": max(0, int(trainer.epoch) + 1), "epochs_limit": train_args["epochs"],
                   "elapsed_seconds": perf_counter() - started, "metrics": getattr(trainer, "metrics", {}),
                   "best_fitness": getattr(trainer, "best_fitness", None), "stop_requested": bool(trainer.stop),
                   "training_guard": guard.to_dict()}
        write_json(run / "progress.json", current)

    def verify_start(trainer):
        if state_fingerprint(trainer.model.state_dict()) != initialization["initial_state_sha256"]:
            raise RuntimeError("actual pre-training weights differ from frozen initialization")
        write_json(run / "initialization_verified.json", {"utc": utc_now(), "status": "EXACT_WEIGHT_MATCH",
                                                         "initial_state_sha256": initialization["initial_state_sha256"]})

    wrapper.add_callback("on_pretrain_routine_end", verify_start)
    wrapper.add_callback("on_fit_epoch_end", progress)
    train_args.update(data=dataset["data_yaml"], project=str(output_root), name=args.stage)
    try:
        result = wrapper.train(trainer=InitializedTrainer, **train_args)
        actual_dir = Path(str(getattr(result, "save_dir", run))).resolve()
        if actual_dir != run:
            raise RuntimeError(f"unexpected training output directory: {actual_dir}")
        best = run / "weights/best.pt"
        if not best.is_file():
            raise RuntimeError("training returned without a best checkpoint")
        if sha256_file(model_path) != args.model_sha256.lower():
            raise RuntimeError("original input checkpoint changed during training")
        export = export_if_available(best, args.stage, run)
        status = "TRAINING_STOPPED_TIME_LIMIT" if guard.stop_reason == "monotonic_hours_limit" else "TRAINING_COMPLETED"
        final = {**review, "status": status, "completed_utc": utc_now(),
                 "elapsed_seconds": perf_counter() - started, "training_guard": guard.to_dict(),
                 "best_checkpoint": {"path": str(best), "sha256": sha256_file(best), "size_bytes": best.stat().st_size},
                 "development_metrics": getattr(result, "results_dict", {}), "export": export}
        write_json(run / "bounded_run_manifest.json", final)
        write_json(run / "progress.json", {"status": final["status"], "stage": args.stage, "utc": utc_now(),
                                          "elapsed_seconds": final["elapsed_seconds"], "best_checkpoint": final["best_checkpoint"]})
        print(json.dumps(json_safe(final), indent=2, allow_nan=False), flush=True)
    except BaseException as error:
        write_json(run / "failure.json", {"stage": args.stage, "utc": utc_now(), "status": "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                                          "error": repr(error), "elapsed_seconds": perf_counter() - started,
                                          "training_guard": guard.to_dict()})
        raise


if __name__ == "__main__":
    main()
