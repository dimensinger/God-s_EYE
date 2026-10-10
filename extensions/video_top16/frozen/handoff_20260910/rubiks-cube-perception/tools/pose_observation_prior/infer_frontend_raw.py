"""GT-free frozen L192 -> all ROIs -> neck_mild inference.

This script is intended to run from ``/home/AI_code/GodsEye_v1`` on
workstation_2.  It enumerates a frozen frame manifest, performs no label reads,
and writes every frame, including zero-box, zero-point and read-error cases.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("frozen_frontend", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def as_numpy(outputs):
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    return [item.detach().float().cpu().numpy() for item in outputs]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/home/AI_code/GodsEye_v1"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-images", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output must be new: {args.output}")

    root = args.root
    # This remote snapshot has the same SHA-256 (7ad6ae...) as the local
    # ``_tools/eval_points_cpu.py`` imported by the frozen neck_mild benchmark.
    frontend_path = root / (
        "artifacts/a192_accuracy_speed_kptr1/revision_r2_20260919/"
        "execution05_20260919_022138/src/eval_points_cpu.py"
    )
    f = load_module(frontend_path)
    sys.path.insert(0, str(root))
    from training.specialized_frontend import L192

    locator_path = root / "artifacts/locator_a192_v2/training/l192_full_run001/weights/best.pt"
    point_path = root / "artifacts/yolom_reverse_ablation_20260920/neck_mild_train/epoch1.torchscript"
    device = torch.device(args.device)
    locator = L192().to(device).eval()
    locator.load_state_dict(torch.load(locator_path, map_location="cpu", weights_only=False)["model"], strict=True)
    points_model = torch.jit.load(str(point_path), map_location=device).eval()
    frames = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_images:
        frames = frames[: args.max_images]
    args.output.mkdir(parents=True)
    output = args.output / "raw_predictions.jsonl"
    cv2.setNumThreads(1)
    started = time.perf_counter()
    counters = {"read_error": 0, "zero_box": 0, "zero_point": 0, "multi_box": 0, "dropped_roi": 0}
    with output.open("w", encoding="utf-8") as stream, torch.inference_mode():
        for index, frame_record in enumerate(frames):
            source = Path(frame_record["source"])
            frame_id = frame_record["frame_id"]
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None:
                counters["read_error"] += 1
                stream.write(json.dumps({**frame_record, "index": index, "status": "READ_ERROR",
                                         "image_hw": None, "detections": [], "rois": [], "points": []}) + "\n")
                continue

            locator_input, transform = f.letterbox(image, 192)
            locator_output = locator(torch.from_numpy(locator_input).to(device))
            boxes, scores, _ = f.decode_l192_locator(as_numpy(locator_output), 192, 0.45, 0.50)
            boxes = f.restore_boxes(boxes, transform, image.shape[:2])
            order = np.argsort(-scores, kind="stable")[:16]
            boxes, scores = boxes[order], scores[order]
            if not len(boxes):
                counters["zero_box"] += 1
            if len(boxes) > 1:
                counters["multi_box"] += 1
            detections = [{"detection_id": int(i), "xyxy": box.tolist(), "confidence": float(scores[i])}
                          for i, box in enumerate(boxes)]
            rois, raw_points = [], []
            for crop_id, box in enumerate(boxes):
                low, high = f.deployed_roi(box, image.shape[:2], 0.25)
                if np.any(high <= low) or (high[0] - low[0]) < 8 or (high[1] - low[1]) < 8:
                    counters["dropped_roi"] += 1
                    continue
                width, height = float(high[0] - low[0]), float(high[1] - low[1])
                roi = f.crop_resize(image, low, high, 320)
                tensor = np.ascontiguousarray(roi[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
                tensor *= np.float32(1 / 255)
                heat, offset = as_numpy(points_model(torch.from_numpy(tensor[None]).to(device)))[:2]
                decoded = f.decode_point_output(heat[0], offset[0], 0.25, 0.25, topk=32)
                roi_record = {
                    "crop_id": crop_id, "detection_id": crop_id,
                    "low_xy": low.tolist(), "high_xy": high.tolist(),
                    "full_to_roi320": [[320.0 / width, 0.0, -320.0 * low[0] / width],
                                        [0.0, 320.0 / height, -320.0 * low[1] / height]],
                    "point_count_before_dedup": len(decoded),
                }
                rois.append(roi_record)
                bw = max(float(box[2] - box[0]), 1e-9)
                bh = max(float(box[3] - box[1]), 1e-9)
                for item in decoded:
                    xy = [float(low[0]) + item["xy_norm"][0] * width,
                          float(low[1]) + item["xy_norm"][1] * height]
                    raw_points.append({
                        "kind": item["kind"], "xy_full": xy,
                        "xy_roi_norm": [float(item["xy_norm"][0]), float(item["xy_norm"][1])],
                        "xy_detector_bbox_norm": [(xy[0] - box[0]) / bw, (xy[1] - box[1]) / bh],
                        "confidence": float(item["confidence"]), "grid_xy": item["grid_xy"],
                        "crop_id": crop_id, "detection_id": crop_id,
                        "crop_low": low.tolist(), "crop_high": high.tolist(),
                        "crop_side_x": width, "crop_side_y": height,
                    })
            points = f.deduplicate_points(raw_points, radius_px=2.0)
            if not points:
                counters["zero_point"] += 1
            for point_id, point in enumerate(points):
                point["point_id"] = point_id
            stream.write(json.dumps({
                **frame_record, "index": index, "status": "OK",
                "image_hw": list(image.shape[:2]), "locator_transform": list(transform),
                "detections": detections, "rois": rois, "raw_point_count": len(raw_points),
                "duplicates_removed": len(raw_points) - len(points), "points": points,
            }, ensure_ascii=False, allow_nan=False) + "\n")
            if (index + 1) % 250 == 0:
                print(json.dumps({"processed": index + 1, "total": len(frames)}), flush=True)

    summary = {
        "schema": "pose-observation-prior-raw-v1", "status": "COMPLETED",
        "frames": len(frames), "elapsed_s": time.perf_counter() - started,
        "counters": counters, "gt_read_during_prediction": False,
        "manifest": str(args.manifest), "manifest_sha256": sha256(args.manifest),
        "models": {"locator": str(locator_path), "locator_sha256": sha256(locator_path),
                   "points": str(point_path), "points_sha256": sha256(point_path)},
        "canonical_frontend": str(frontend_path), "canonical_frontend_sha256": sha256(frontend_path),
        "contract": {"letterbox": "canonical", "locator": [192, 0.45, 0.50, 16],
                     "roi_margin_each_side": 0.25, "point": [320, 0.25, 0.25, 32],
                     "cross_roi_dedup_px": 2.0},
    }
    (args.output / "inference_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
