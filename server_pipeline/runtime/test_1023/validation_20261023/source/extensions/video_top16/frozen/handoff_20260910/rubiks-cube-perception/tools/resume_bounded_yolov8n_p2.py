"""Resume this experiment's interrupted detector with its remaining budget.

Review is read-only apart from writing the requested audit record. The caller
must snapshot the original checkpoint and provide an external timeout covering
setup, training and final validation. No dataset, optimizer or epoch schedule
is intentionally changed during resumption.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from ultralytics_training_guard import attach_bounded_training_guard


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024*1024), b""):
            digest.update(data)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--dataset-manifest-sha256", required=True)
    parser.add_argument("--original-review", type=Path, required=True)
    parser.add_argument("--original-review-sha256", required=True)
    parser.add_argument("--remaining-seconds", type=float, required=True)
    parser.add_argument("--record-directory", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.remaining_seconds) or not 0 < args.remaining_seconds <= 12*3600:
        parser.error("remaining budget must be within (0,43200] seconds")
    checkpoint = args.checkpoint.resolve()
    if sha256(checkpoint) != args.checkpoint_sha256:
        parser.error("checkpoint SHA mismatch")
    records = args.record_directory.resolve()
    records.mkdir(parents=True, exist_ok=True)
    config_home = records/"ultralytics_config"
    config_home.mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_home)
    import torch
    import ultralytics
    from ultralytics import YOLO
    if ultralytics.__version__ != "8.4.37":
        parser.error("resume must use the original Ultralytics 8.4.37")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    train_args = saved["train_args"]
    epoch = int(saved.get("epoch", -1))
    if not 0 <= epoch < 119 or saved.get("optimizer") is None or saved.get("ema") is None:
        parser.error("checkpoint lacks a resumable epoch, optimizer or EMA")
    if (train_args.get("epochs") != 120 or train_args.get("time") is not None
            or train_args.get("amp") is not False
            or any(float(train_args.get(k, -1)) != 0 for k in ("fliplr", "flipud", "copy_paste"))):
        parser.error("checkpoint training configuration differs from the frozen bounds")
    dataset_root = Path(train_args["data"]).resolve().parent
    manifest_path = dataset_root/"dataset_manifest.json"
    if sha256(manifest_path) != args.dataset_manifest_sha256:
        parser.error("dataset manifest SHA mismatch")
    if sha256(args.original_review) != args.original_review_sha256:
        parser.error("original launch review SHA mismatch")
    original_review = json.loads(args.original_review.read_text())
    for filename in ("train.txt", "development.txt"):
        expected = original_review["list_sha256"][filename]
        if sha256(dataset_root/filename) != expected:
            parser.error(f"{filename} SHA mismatch")
    original_output = Path(train_args["save_dir"]).resolve()
    if not original_output.is_dir():
        parser.error("original run directory must exist")
    review = {
        "status": "RESUME_READY" if not args.execute else "RESUMING",
        "logical_training_run": 3,
        "checkpoint": str(checkpoint), "checkpoint_sha256": args.checkpoint_sha256,
        "completed_epochs": epoch+1, "next_epoch_one_based": epoch+2,
        "total_epochs_limit": 120, "remaining_seconds": args.remaining_seconds,
        "original_output": str(original_output), "dataset_manifest_sha256": args.dataset_manifest_sha256,
        "original_review_sha256": args.original_review_sha256,
        "optimizer_state_entries": len(saved["optimizer"]["state"]),
        "EMA_present": True, "ultralytics_version": ultralytics.__version__,
        "resume_semantics": "Checkpoint epoch/optimizer/EMA restored; random augmentation stream is not asserted bit-identical to uninterrupted training.",
    }
    (records/"resume_review.json").write_text(json.dumps(review, indent=2)+"\n")
    print(json.dumps(review, indent=2), flush=True)
    if not args.execute:
        return
    del saved
    model = YOLO(str(checkpoint), task="detect")
    guard = attach_bounded_training_guard(model, epochs_limit=120, hours_limit=args.remaining_seconds/3600)

    def verify_resumed_state(trainer):
        if trainer.start_epoch != epoch+1 or trainer.epochs != 120:
            raise AssertionError("resume epoch differs from frozen checkpoint")
        if Path(trainer.save_dir).resolve() != original_output:
            raise AssertionError("resume attempted to create a different training run")
        if trainer.args.time is not None or trainer.args.amp is not False:
            raise AssertionError("resume changed time/precision configuration")
        if not trainer.optimizer.state:
            raise AssertionError("optimizer state was not restored")
        (records/"resumed_state_verified.json").write_text(json.dumps({
            "start_epoch_zero_based": trainer.start_epoch,
            "total_epochs": trainer.epochs, "save_dir": str(trainer.save_dir),
            "optimizer_states": len(trainer.optimizer.state), "ultralytics_time": trainer.args.time,
        }, indent=2)+"\n")

    model.add_callback("on_train_start", verify_resumed_state)
    model.train(resume=True, device=0, workers=8, time=None)
    final = {**review, "status": "TRAINING_CALL_RETURNED", "guard": guard.to_dict()}
    (records/"resume_completed.json").write_text(json.dumps(final, indent=2)+"\n")


if __name__ == "__main__":
    main()
