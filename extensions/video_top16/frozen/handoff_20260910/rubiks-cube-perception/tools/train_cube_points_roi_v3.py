#!/usr/bin/env python3
"""Controlled B warm-start finetuning: actual training ROIs, with or without frozen-teacher classification loss."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import copy, deepcopy
import importlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools import train_cube_cascade_stage as v1
from tools.ultralytics_training_guard import attach_bounded_training_guard

EXTRA_SOURCE_HASHES = {
    "engine/validator.py": "c3f35c30d84ad29e48028940c13616ef63cb9f6ed28d07ab6e81ea9adb90fc77",
    "models/yolo/detect/val.py": "0385bcfdf1d2f35fd46782331272ae35673083b7c2d0ada4dd58b786d2030725",
    "models/yolo/detect/train.py": "47d555fa1de2c496d3bff80196f4b6a24fd0123ecb3db4a638987e32303527d7",
    "data/base.py": "329bf0a8788d4774483ab1628d3204793cf15e3d29c9f24ce6f3fbe3e58e3098",
    "data/augment.py": "37a32d0d0555db44bd84f149673d9a85d7be1529e793e4e204a5001b62201dae",
}
POINT_KEYS = ("points/f1_5px", "points/pck_5px", "points/pck_2px", "points/fp_5px", "points/fn_5px")


def load_profile(config_path: Path, profile: str):
    config = json.loads(config_path.read_text())
    if config['schema'] != 'cube-points-roi-config-v3' or config['ultralytics_version'] != v1.EXPECTED_VERSION:
        raise ValueError('unexpected round3 configuration')
    base = ROOT / config['base_config']
    if v1.sha256_file(base) != config['base_config_sha256'] or v1.sha256_file(Path(v1.__file__)) != config['base_launcher_sha256']:
        raise ValueError('frozen base changed')
    _, _, original = v1.load_stage_config(base, 'points')
    selected = config['profiles'][profile]
    args = {**original, **config['common_overrides']}
    if args['imgsz'] != 256 or args['batch'] != 64 or args['workers'] != 4 or str(args['device']) != '0':
        raise ValueError('ROI256 batch64 workers4 GPU0 required')
    if args['amp'] is not False or args['resume'] is not False or args['seed'] != 20260911:
        raise ValueError('FP32 independent warm start and shared seed required')
    if any(float(args[k]) != 0 for k in ('flipud','fliplr','copy_paste','translate','scale','mosaic','degrees','mixup','cutmix')):
        raise ValueError('online geometry must preserve the actual training crops')
    if args['epochs'] != 60 or args['patience'] != 15 or args['optimizer'] != 'MuSGD' or args['lr0'] != .001:
        raise ValueError('reviewed finetuning bounds changed')
    if selected['distillation_weight'] != (0. if profile == 'roi_finetune' else .5):
        raise ValueError('only the teacher loss may differ between profiles')
    return config, selected, args


def load_point_references(root: Path):
    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    alignment = manifest.get("supervision_alignment", {})
    if alignment.get('method') != 'original_box_affine_to_frozen_train_locator_crop':
        raise ValueError('round3 original-box crop supervision required')
    audit = manifest['predicted_roi_training']
    if not audit['train_only'] or not audit['validation_unchanged']:
        raise ValueError('training-only new ROIs and unchanged validation required')
    reference_path = v1.safe_file(root, alignment["point_metric_gt"])
    references = {}
    for line in reference_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        image = v1.safe_file(root, row["image"])
        if str(image) in references:
            raise ValueError("duplicate manual-point reference image")
        crop = row["crop_xyxy"]
        if len(crop) != 4 or not all(isinstance(x, int) for x in crop) or crop[2] <= crop[0] or crop[3] <= crop[1]:
            raise ValueError("invalid manual-point reference crop")
        for point in row["points"]:
            if point["class_id"] not in (0, 1) or len(point["xy_original_px"]) != 2 or not all(math.isfinite(x) for x in point["xy_original_px"]):
                raise ValueError("invalid independent manual point")
        references[str(image)] = row
    val_list = v1.safe_file(root, manifest["stages"]["points"]["val"])
    images = set()
    for line in val_list.read_text(encoding="utf-8").splitlines():
        if line.strip():
            path = Path(line.strip())
            images.add(str((path if path.is_absolute() else val_list.parent / path).resolve()))
    if not images or set(references) != images:
        raise ValueError("manual-point reference images must exactly cover the validation image list")
    return references, {"path": str(reference_path), "sha256": v1.sha256_file(reference_path),
                        "images": len(references), "points": sum(len(x["points"]) for x in references.values()),
                        "alignment": alignment}


def match_counts(gt_xy, gt_class, pred_xy, pred_class, threshold):
    """Maximum-cardinality same-class distance matching; every extra point is FP."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    gt_xy = np.asarray(gt_xy, dtype=np.float64).reshape(-1, 2)
    pred_xy = np.asarray(pred_xy, dtype=np.float64).reshape(-1, 2)
    gt_class, pred_class = np.asarray(gt_class), np.asarray(pred_class)
    if not np.isfinite(gt_xy).all() or not np.isfinite(pred_xy).all() or threshold <= 0:
        raise ValueError("point matching requires finite points and a positive threshold")
    ng, npred = len(gt_xy), len(pred_xy)
    if len(gt_class) != ng or len(pred_class) != npred:
        raise ValueError("point classes and coordinates have different lengths")
    if not ng or not npred:
        return {"tp": 0, "fp": npred, "fn": ng, "gt": ng, "predictions": npred}
    distance = np.linalg.norm(gt_xy[:, None] - pred_xy[None], axis=2)
    valid = (distance <= threshold) & (gt_class[:, None] == pred_class[None])
    # Each unmatched GT costs 1; the sum of all valid edge costs is <1.
    # This prioritizes match count before distance and cannot assign duplicates.
    cost = np.ones((ng, npred + ng), dtype=np.float64)
    cost[:, :npred] = np.where(valid, distance / ((threshold + 1) * (ng + 1)), 2.)
    rows, columns = linear_sum_assignment(cost)
    tp = sum(int(c < npred and valid[r, c]) for r, c in zip(rows, columns))
    return {"tp": tp, "fp": npred - tp, "fn": ng - tp, "gt": ng, "predictions": npred}


def restore_centers(boxes, ratio_pad, ori_shape, input_shape, crop):
    """Undo the loader's actual per-axis integer resize and exact letterbox pad."""
    import numpy as np
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    gains, padding = ratio_pad
    gy, gx = map(float, gains)
    left, top = map(float, padding)
    oh, ow = map(int, ori_shape)
    ih, iw = map(int, input_shape)
    if min(gx, gy) <= 0 or (crop[3] - crop[1], crop[2] - crop[0]) != (oh, ow):
        raise ValueError("ROI dimensions or letterbox gains are inconsistent")
    content_w, content_h = round(ow * gx), round(oh * gy)
    # Eval LetterBox uses scaleup=False; the preceding loader already fits the
    # image. Fail if an unrecorded second resize makes ratio_pad incomplete.
    if iw - content_w - 2 * left not in (0, 1) or ih - content_h - 2 * top not in (0, 1):
        raise ValueError("validation applied an unrecorded resize or noncentral padding")
    restored = (boxes - [left, top, left, top]) / [gx, gy, gx, gy]
    # Match the deployed predictor: scale/clamp corners before taking the
    # center. Raw manual GT points are never replaced by clipped-label centers.
    restored[:, [0, 2]] = np.clip(restored[:, [0, 2]], 0, ow)
    restored[:, [1, 3]] = np.clip(restored[:, [1, 3]], 0, oh)
    return (restored[:, :2] + restored[:, 2:]) / 2. + crop[:2]


def summarize_point_counts(totals):
    result = {}
    for threshold in (2, 5):
        count = dict(totals[threshold])
        count["pck"] = count["tp"] / count["gt"] if count["gt"] else 0.
        count["precision"] = count["tp"] / count["predictions"] if count["predictions"] else 0.
        denominator = 2 * count["tp"] + count["fp"] + count["fn"]
        count["f1"] = 2 * count["tp"] / denominator if denominator else 0.
        result[str(threshold)] = count
    result["selection_tuple"] = [result["5"]["f1"], result["5"]["pck"], result["2"]["pck"], -result["5"]["fp"]]
    return result


@contextmanager
def preserve_random_state(torch, device):
    """Additional diagnostics cannot consume the training process RNG streams."""
    import numpy as np
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)


def optimizer_report(optimizer):
    groups = []
    for group in optimizer.param_groups:
        groups.append({"parameter_tensors": len(group["params"]), "parameter_elements": sum(p.numel() for p in group["params"]),
                       **{key: v1.json_safe(group.get(key)) for key in ("lr", "momentum", "betas", "weight_decay", "nesterov", "use_muon", "param_group")}})
    return {"type": type(optimizer).__name__, "groups": groups}


def verify_optimizer(report, args, expected_decay):
    if report["type"] != args["optimizer"]:
        raise RuntimeError("actual optimizer class differs from the explicit profile")
    active = [g for g in report["groups"] if g["parameter_elements"]]
    if not active or not any(g["weight_decay"] == expected_decay for g in active):
        raise RuntimeError("actual active optimizer groups do not have expected effective weight decay")
    if any(g["weight_decay"] not in (0., expected_decay) for g in active):
        raise RuntimeError("unexpected optimizer weight decay")
    if args["optimizer"] == "MuSGD" and any(g["momentum"] != .9 for g in active):
        raise RuntimeError("MuSGD momentum differs from the original executed recipe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=("roi_finetune", "roi_distill"))
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--dataset-manifest-sha256", required=True)
    parser.add_argument("--artifact-manifest-sha256", required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cube-points-roi-v3.json")
    parser.add_argument("--initial-state-reference", type=Path)
    parser.add_argument("--review-output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config, profile, train_args = load_profile(args.config.resolve(), args.profile)
    dataset_root, output_root, model_path = args.dataset_root.resolve(), args.output_root.resolve(), args.model.resolve()
    run = output_root / args.profile
    if run.exists():
        parser.error(f"run directory already exists: {run}")
    if args.model_sha256.lower() != config["expected_pretrained_sha256"] or not model_path.is_file() or v1.sha256_file(model_path) != args.model_sha256.lower():
        parser.error("source checkpoint differs from the frozen B point-best checkpoint")
    reference_path = args.config.resolve()
    expected_initial = config['expected_initial_state_sha256']
    if profile['distillation_weight']:
        teacher_path = Path(config['teacher']['path'])
        if v1.sha256_file(teacher_path) != config['teacher']['sha256']:
            parser.error('frozen original teacher checkpoint changed')
    dataset = v1.verify_dataset(dataset_root, "points", args.dataset_manifest_sha256, args.artifact_manifest_sha256)
    point_references, point_reference_audit = load_point_references(dataset_root)
    from importlib import metadata
    if metadata.version("ultralytics") != v1.EXPECTED_VERSION:
        parser.error("requires existing Ultralytics 8.4.37; no install/upgrade is performed")
    config_home = output_root / "ultralytics_config"
    config_home.mkdir(parents=True, exist_ok=True)
    os.environ.update({"YOLO_AUTOINSTALL": "false", "YOLO_OFFLINE": "true", "YOLO_CONFIG_DIR": str(config_home),
                       "WANDB_DISABLED": "true", "COMET_MODE": "DISABLED", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    import numpy as np
    import scipy.optimize  # import before seeding, never lazily during an epoch
    import torch
    import yaml
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils import nms
    from ultralytics.utils.torch_utils import init_seeds, strip_optimizer
    package_root = Path(ultralytics.__file__).resolve().parent
    source_hashes = {}
    for module, expected in v1.EXPECTED_SOURCE_HASHES.items():
        path = Path(importlib.import_module("ultralytics." + module).__file__)
        source_hashes[module] = v1.sha256_file(path)
        if source_hashes[module] != expected:
            parser.error(f"audited framework source changed: {module}")
    for relative, expected in EXTRA_SOURCE_HASHES.items():
        source_hashes[relative] = v1.sha256_file(package_root / relative)
        if source_hashes[relative] != expected:
            parser.error(f"audited validation/coordinate source changed: {relative}")
    if set(train_args) - set(DEFAULT_CFG_DICT):
        parser.error("profile contains unsupported training arguments")
    init_seeds(seed=train_args["seed"], deterministic=True)
    wrapper = YOLO(str(model_path), task="detect")
    source = wrapper.model.float()
    if (type(source).__name__ != 'DetectionModel' or source.stride.tolist() != [4,8,16,32]
            or v1.normalized_names(source.names) != {0:'center',1:'vertex'}
            or sum(p.numel() for p in source.parameters()) != 2926824):
        parser.error('requires the frozen B point-best nano P2 model')
    target = deepcopy(source)
    target.criterion = None
    initialization = {'method':'warm_start_B_best_points_all_weights',
                      'source_sha256':args.model_sha256.lower(),
                      'initial_state_sha256':v1.state_fingerprint(target.state_dict())}
    if initialization['initial_state_sha256'] != expected_initial:
        parser.error('B warm-start weights differ from frozen fingerprint')
    wrapper.model = target
    wrapper.task = "detect"
    full_args = {**DEFAULT_CFG_DICT, **train_args}
    accumulation = max(round(full_args["nbs"] / full_args["batch"]), 1)
    effective_decay = full_args["weight_decay"] * full_args["batch"] * accumulation / full_args["nbs"]
    if effective_decay != profile["effective_weight_decay"]:
        parser.error("batch/accumulation scaling changed the intended weight decay")
    probe = DetectionTrainer.__new__(DetectionTrainer)
    probe.args, probe.data = SimpleNamespace(**full_args), {"nc": 2}
    with preserve_random_state(torch, torch.device("cpu")):
        probe_optimizer = probe.build_optimizer(target, name=full_args["optimizer"], lr=full_args["lr0"],
                                                 momentum=full_args["momentum"], decay=effective_decay, iterations=1)
        optimizer_preflight = optimizer_report(probe_optimizer)
    verify_optimizer(optimizer_preflight, full_args, effective_decay)
    del probe_optimizer, probe
    pv = config["point_validation"]

    class PointValidator(DetectionValidator):
        @property
        def metric_keys(self):
            return list(super().metric_keys) + list(POINT_KEYS)

        def init_metrics(self, model):
            super().init_metrics(model)
            self.point_totals = {t: {k: 0 for k in ("tp", "fp", "fn", "gt", "predictions")} for t in (2, 5)}
            self.point_seen = set()
            self.last_point_metrics = None

        def postprocess(self, preds):
            # Preserve the standard multi-label mAP path exactly. The separate
            # deployment-style argmax NMS consumes the existing forward output.
            with preserve_random_state(torch, self.device):
                # NMS can replace xywh in-place with xyxy. Clone before either
                # NMS call so point diagnostics cannot alter standard mAP.
                raw = preds[0] if isinstance(preds, (tuple, list)) else preds
                point_raw = nms.non_max_suppression(raw.clone(), pv["confidence"], pv["nms_iou"], nc=0,
                                                     multi_label=False, agnostic=False, max_det=pv["max_det"],
                                                     end2end=False, rotated=False)
                self.point_predictions = [{"boxes": p[:, :4].detach().cpu().numpy(),
                                           "classes": p[:, 5].detach().cpu().numpy().astype(np.int64)} for p in point_raw]
            return super().postprocess(preds)

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            with preserve_random_state(torch, self.device):
                for i, pred in enumerate(self.point_predictions):
                    image = str(Path(batch["im_file"][i]).resolve())
                    if image in self.point_seen or image not in point_references:
                        raise RuntimeError("unexpected or duplicate manual-point validation image")
                    self.point_seen.add(image)
                    truth = point_references[image]
                    xy = restore_centers(pred["boxes"], batch["ratio_pad"][i], batch["ori_shape"][i],
                                         batch["img"].shape[2:], truth["crop_xyxy"])
                    gt_xy = [p["xy_original_px"] for p in truth["points"]]
                    gt_classes = [p["class_id"] for p in truth["points"]]
                    for threshold in (2, 5):
                        counts = match_counts(gt_xy, gt_classes, xy, pred["classes"], threshold)
                        for key, value in counts.items():
                            self.point_totals[threshold][key] += value

        def get_stats(self):
            result = super().get_stats()
            if self.point_seen != set(point_references):
                raise RuntimeError("point metrics did not visit every frozen validation ROI")
            summary = summarize_point_counts(self.point_totals)
            summary.update(images=len(self.point_seen), reference="independent original manual points",
                           confidence=pv["confidence"], nms_iou=pv["nms_iou"], scope="development ROI component only")
            self.last_point_metrics = summary
            return {**result, "points/f1_5px": summary["5"]["f1"], "points/pck_5px": summary["5"]["pck"],
                    "points/pck_2px": summary["2"]["pck"], "points/fp_5px": summary["5"]["fp"], "points/fn_5px": summary["5"]["fn"]}

    class AlignmentTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if v1.normalized_names(self.data["names"]) != {0: "center", 1: "vertex"}:
                raise RuntimeError("trainer classes differ from the review")
            model = deepcopy(target)
            if v1.state_fingerprint(model.state_dict()) != expected_initial:
                raise RuntimeError("trainer initial weights differ from B point-best")
            return model

        def get_validator(self):
            self.loss_names = "box_loss", "cls_loss", "dfl_loss"
            return PointValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

        def build_optimizer(self, model, name="auto", lr=.001, momentum=.9, decay=1e-5, iterations=1e5):
            optimizer = super().build_optimizer(model, name=name, lr=lr, momentum=momentum, decay=decay, iterations=iterations)
            actual = optimizer_report(optimizer)
            verify_optimizer(actual, full_args, effective_decay)
            v1.write_json(run / "optimizer_verified.json", {"utc": v1.utc_now(), "optimizer": actual,
                                                           "effective_weight_decay": decay, "profile": args.profile})
            return optimizer

    review = {"schema": "cube-points-roi-launch-v3", "profile": args.profile,
              "status": "LAUNCHING" if args.execute else "READY_NOT_LAUNCHED", "utc": v1.utc_now(),
              "config_sha256": v1.sha256_file(args.config.resolve()), "launcher_sha256": v1.sha256_file(Path(__file__)),
              "base_launcher_sha256": config["base_launcher_sha256"], "base_config_sha256": config["base_config_sha256"],
              "source_model": {"path": str(model_path), "sha256": args.model_sha256.lower()},
              "dataset": dataset, "point_references": point_reference_audit,
              "initial_state_reference": {"path": str(reference_path), "sha256": v1.sha256_file(reference_path)},
              "model": {"initialization": initialization, "parameters": sum(p.numel() for p in target.parameters()), "names": target.names, "strides": target.stride.tolist()},
              "initial_state_matches_B_best_points": True, "training_args": train_args, "optimizer_preflight": optimizer_preflight,
              "profile_notes": profile, "point_validation": pv, "run_directory": str(run),
              "early_stopping": "unchanged standard box-mAP fitness; point selection only saves an additional checkpoint",
              "environment": {"python": sys.version, "torch": torch.__version__, "ultralytics": ultralytics.__version__, "source_hashes": source_hashes, "automatic_install": False},
              "bounds": {"training_hours": config["training_hours_limit"], "external_timeout_hours_required": 12},
              "quality_status": "DEVELOPMENT_COMPONENT_COMPARISON_NOT_END_TO_END_OR_FACELET_ACCEPTANCE"}
    if args.review_output:
        v1.write_json(args.review_output.resolve(), review)
    print(json.dumps(v1.json_safe(review), indent=2, allow_nan=False), flush=True)
    if not args.execute:
        return
    guard = attach_bounded_training_guard(wrapper, epochs_limit=train_args["epochs"], hours_limit=config["training_hours_limit"])
    started = perf_counter()
    selected_best = {"key": None, "epoch": None, "metrics": None}

    def verify_start(trainer):
        if v1.state_fingerprint(trainer.model.state_dict()) != expected_initial:
            raise RuntimeError("actual pre-training weights differ from the frozen B point-best weights")
        v1.write_json(run / "initialization_verified.json", {"status": "EXACT_B_POINT_BEST_WEIGHT_MATCH", "utc": v1.utc_now(), "initial_state_sha256": expected_initial})
        v1.write_json(run / "launch_review.json", review)
        if profile['distillation_weight']:
            from tools.cube_point_distillation import TeacherGuidedLoss
            with preserve_random_state(torch, trainer.device):
                teacher = YOLO(str(teacher_path)).model.float().to(trainer.device).eval()
                teacher.requires_grad_(False)
                if teacher.names != {0:'cube',1:'center',2:'vertex'} or teacher.stride.tolist() != [4,8,16,32]:
                    raise RuntimeError('teacher mapping or pyramid differs')
                trainer.model.criterion = TeacherGuidedLoss(trainer.model, teacher, profile['distillation_weight'])
            if isinstance(getattr(trainer.ema.ema, 'criterion', None), TeacherGuidedLoss):
                raise RuntimeError('teacher must not be attached to inference EMA')
            v1.write_json(run / 'distillation_audit.json', trainer.model.criterion.audit())


    def record_and_select(trainer):
        metrics = trainer.validator.last_point_metrics
        if metrics is None:
            raise RuntimeError("checkpoint save has no independently computed point metrics")
        epoch = int(trainer.epoch) + 1
        if profile['distillation_weight']:
            v1.write_json(run / 'distillation_audit.json', trainer.model.criterion.audit())
            if epoch == 1:
                saved = torch.load(trainer.last, map_location='cpu', weights_only=False)['ema']
                if sum(p.numel() for p in saved.parameters()) != 2926824 or type(getattr(saved,'criterion',None)).__name__ == 'TeacherGuidedLoss':
                    raise RuntimeError('training teacher leaked into inference checkpoint')
                v1.write_json(run / 'inference_checkpoint_audit.json', {'teacher_in_checkpoint':False,'parameters':2926824})
                del saved

        record = {"epoch": epoch, "utc": v1.utc_now(), **metrics}
        with (run / "point_metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(v1.json_safe(record), allow_nan=False) + "\n")
        key = tuple(metrics["selection_tuple"])
        if selected_best["key"] is None or key > selected_best["key"]:
            checkpoint = Path(trainer.last)
            if not checkpoint.is_file():
                raise RuntimeError("point selection cannot find the just-saved epoch checkpoint")
            destination = run / "weights/best_points.pt"
            temporary = destination.with_suffix(".pt.tmp")
            shutil.copyfile(checkpoint, temporary)
            temporary.replace(destination)
            selected_best.update(key=key, epoch=epoch, metrics=metrics)
            v1.write_json(run / "best_points_selection.json", {"epoch": epoch, "metrics": metrics,
                                                               "checkpoint": str(destination), "sha256": v1.sha256_file(destination),
                                                               "selection_tuple": pv["selection_tuple"], "fitness_unchanged": True})

    def progress(trainer):
        v1.write_json(run / "progress.json", {"status": "RUNNING", "profile": args.profile, "utc": v1.utc_now(),
                                              "completed_epochs": int(trainer.epoch) + 1, "epochs_limit": train_args["epochs"],
                                              "elapsed_seconds": perf_counter() - started, "metrics": getattr(trainer, "metrics", {}),
                                              "best_points_epoch": selected_best["epoch"], "training_guard": guard.to_dict()})

    wrapper.add_callback("on_pretrain_routine_end", verify_start)
    wrapper.add_callback("on_model_save", record_and_select)
    wrapper.add_callback("on_fit_epoch_end", progress)
    train_args.update(data=dataset["data_yaml"], project=str(output_root), name=args.profile)
    try:
        result = wrapper.train(trainer=AlignmentTrainer, **train_args)
        if Path(str(getattr(result, "save_dir", run))).resolve() != run:
            raise RuntimeError("training output directory changed")
        standard_best, point_best = run / "weights/best.pt", run / "weights/best_points.pt"
        if not standard_best.is_file() or not point_best.is_file():
            raise RuntimeError("training returned without both standard and point-selected checkpoints")
        strip_optimizer(point_best)
        if v1.sha256_file(model_path) != args.model_sha256.lower():
            raise RuntimeError("source pretrained model changed during training")
        point_checkpoint = {"path": str(point_best), "sha256": v1.sha256_file(point_best), "epoch": selected_best["epoch"], "metrics": selected_best["metrics"]}
        v1.write_json(run / "best_points_selection.json", {**point_checkpoint, "selection_tuple": pv["selection_tuple"], "fitness_unchanged": True})
        final = {**review, "status": "TRAINING_STOPPED_TIME_LIMIT" if guard.stop_reason == "monotonic_hours_limit" else "TRAINING_COMPLETED",
                 "completed_utc": v1.utc_now(), "elapsed_seconds": perf_counter() - started, "training_guard": guard.to_dict(),
                 "best_checkpoint": {"path": str(standard_best), "sha256": v1.sha256_file(standard_best)},
                 "best_points_checkpoint": point_checkpoint, "development_metrics_standard_best": getattr(result, "results_dict", {})}
        v1.write_json(run / "bounded_run_manifest.json", final)
        v1.write_json(run / "progress.json", {"status": final["status"], "profile": args.profile, "utc": v1.utc_now(),
                                              "best_points_epoch": selected_best["epoch"], "elapsed_seconds": final["elapsed_seconds"]})
        print(json.dumps(v1.json_safe(final), indent=2, allow_nan=False), flush=True)
    except BaseException as error:
        v1.write_json(run / "failure.json", {"status": "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED",
                                             "profile": args.profile, "utc": v1.utc_now(), "error": repr(error),
                                             "training_guard": guard.to_dict(), "elapsed_seconds": perf_counter() - started})
        raise


if __name__ == "__main__":
    main()
