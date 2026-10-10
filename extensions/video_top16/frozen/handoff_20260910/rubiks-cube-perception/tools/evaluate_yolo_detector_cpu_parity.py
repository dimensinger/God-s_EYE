#!/usr/bin/env python3
"""Run the fixed ten-oracle-ROI CPU detector parity smoke.

The reference is the already frozen Ultralytics/PyTorch result for the same
interim checkpoint and ten development images.  This remains a human-ROI,
teacher-exposed development diagnostic.  It is not a blind, autonomous,
facelet-IoU, formal latency, or production-quality result.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, time


for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from core.perception.yolo_detector_cpu import YoloPointDetectorCPU  # noqa: E402


DEFAULT_MANIFEST = (
    ROOT / "artifacts/vision_cpu"
    / "yolo_detector_cpu_interim_np2_epoch23_20260911_01/manifest.json"
)
DEFAULT_REFERENCE = (
    ROOT / "artifacts/vision_cpu"
    / "interim_np2_run3_static256_fp32_backend_smoke_20260911_01/per_frame.jsonl"
)
DEFAULT_EVALUATION = ROOT / "external/evaluation_dev/evaluation_manifest.jsonl"
REFERENCE_SUMMARY = DEFAULT_REFERENCE.with_name("summary.json")
EXPECTED_REFERENCE_SHA256 = "eab0233ff34d9c0adca70fbe4d8c5966bec84e1bb9814b57bd534032cf9133be"
EXPECTED_REFERENCE_SUMMARY_SHA256 = "aa5786e98c93cfcfb88cecf98e7eefb3a5d678162fd101cc953e5ca58f133330"
PARITY_LIMITS = {
    "center_drift_px": 0.25,
    "box_coordinate_max_abs_px": 0.25,
    "confidence_abs_error": 0.0001,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"JSONL row {line_number} is not an object")
                yield value


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def percentile(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    if not np.isfinite(values).all():
        raise ValueError("nonfinite metric")
    return {
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def pair_detections(reference, candidate):
    per_class = {}
    all_center, all_box, all_score = [], [], []
    counts_equal = True
    for kind in ("cube", "center", "vertex"):
        expected = [item for item in reference if item["kind"] == kind]
        actual = [item for item in candidate if item["kind"] == kind]
        counts_equal &= len(expected) == len(actual)
        pairs = []
        if expected and actual:
            expected_center = np.asarray([
                item["centre_full"] for item in expected
            ], dtype=np.float64)
            actual_center = np.asarray([
                item["xy_full"] for item in actual
            ], dtype=np.float64)
            distance = np.linalg.norm(
                expected_center[:, None, :] - actual_center[None, :, :], axis=2
            )
            rows, columns = linear_sum_assignment(distance)
            for left, right in zip(rows.tolist(), columns.tolist()):
                center_error = float(distance[left, right])
                box_error = float(np.max(np.abs(
                    np.asarray(expected[left]["box_xyxy_full"], dtype=np.float64)
                    - np.asarray(actual[right]["box_xyxy_full"], dtype=np.float64)
                )))
                score_error = abs(
                    float(expected[left]["confidence"])
                    - float(actual[right]["confidence_raw"])
                )
                pairs.append({
                    "reference_index": left,
                    "candidate_index": right,
                    "center_drift_px": center_error,
                    "box_coordinate_max_abs_px": box_error,
                    "confidence_abs_error": score_error,
                })
                all_center.append(center_error)
                all_box.append(box_error)
                all_score.append(score_error)
        per_class[kind] = {
            "reference_count": len(expected),
            "candidate_count": len(actual),
            "matched_count": len(pairs),
            "pairs": pairs,
        }
    return {
        "counts_equal": bool(counts_equal),
        "point_counts_equal": all(
            per_class[kind]["reference_count"] == per_class[kind]["candidate_count"]
            for kind in ("vertex", "center")
        ),
        "cube_diagnostic_counts_equal": (
            per_class["cube"]["reference_count"]
            == per_class["cube"]["candidate_count"]
        ),
        "per_class": per_class,
        "center_drift_px": all_center,
        "box_coordinate_max_abs_px": all_box,
        "confidence_abs_error": all_score,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--backend", required=True, choices=("onnxruntime", "openvino"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for path in (args.manifest, args.reference, args.evaluation):
        if not path.is_file():
            parser.error(f"missing input: {path}")
    if args.output.exists():
        parser.error("output must be a new directory")
    return args


def main(argv=None):
    args = parse_args(argv)
    if sha256_file(args.reference) != EXPECTED_REFERENCE_SHA256:
        raise ValueError("the fixed ten-frame Ultralytics reference changed")
    if (args.reference.resolve() != DEFAULT_REFERENCE.resolve()
            or not REFERENCE_SUMMARY.is_file()
            or sha256_file(REFERENCE_SUMMARY) != EXPECTED_REFERENCE_SUMMARY_SHA256):
        raise ValueError("reference is not the frozen epoch-23 comparison artifact")
    reference_rows = list(iter_jsonl(args.reference))
    evaluation_rows = list(iter_jsonl(args.evaluation))[:10]
    if len(reference_rows) != 10 or len(evaluation_rows) != 10:
        raise ValueError("parity smoke is fixed to the existing ten records")
    args.output.mkdir(parents=True)
    process = psutil.Process()
    rss_before = process.memory_info().rss
    loaded_at = perf_counter()
    detector = YoloPointDetectorCPU(args.manifest, backend=args.backend, threads=2)
    model_load_ms = (perf_counter() - loaded_at) * 1000
    rss_after_load = process.memory_info().rss

    def load_bound_image(record):
        image_record = record.get("image", {})
        path = Path(image_record.get("local_path") or image_record.get("path", ""))
        if not path.is_file() or sha256_file(path) != image_record.get("sha256"):
            raise ValueError(f"development image bytes changed: {record.get('sample_id')}")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if (image is None or list(image.shape[:2])
                != [record.get("image_height"), record.get("image_width")]):
            raise ValueError(f"development image decode mismatch: {record.get('sample_id')}")
        return image, path

    first_image, _ = load_bound_image(evaluation_rows[0])
    detector.infer(
        first_image,
        frame_id=0,
        timestamp_s=evaluation_rows[0]["timestamp_sec"],
        roi_xyxy=reference_rows[0]["oracle_roi_xyxy"],
    )
    rows = []
    rss_samples = [rss_before, rss_after_load, process.memory_info().rss]
    for frame_id, (evaluation, reference) in enumerate(zip(
        evaluation_rows, reference_rows
    )):
        if (str(evaluation.get("sample_id")) != str(reference.get("sample_id"))
                or str(evaluation.get("video_id")) != str(reference.get("video_id"))
                or reference.get("frame_id") != frame_id):
            raise ValueError("evaluation/reference record order changed")
        image, image_path = load_bound_image(evaluation)
        result = detector.infer(
            image,
            frame_id=frame_id,
            timestamp_s=evaluation["timestamp_sec"],
            roi_xyxy=reference["oracle_roi_xyxy"],
        )
        candidate_detections = sorted(
            result["cube_diagnostics"] + result["candidates"],
            key=lambda item: item["rank"],
        )
        reference_detections = reference["detections"]["pytorch_cpu"]
        parity = pair_detections(reference_detections, candidate_detections)
        row = {
            "frame_id": frame_id,
            "sample_id": str(evaluation["sample_id"]),
            "video_id": str(evaluation["video_id"]),
            "image_path": str(image_path.resolve()),
            "image_sha256": evaluation["image"]["sha256"],
            "oracle_roi_xyxy": reference["oracle_roi_xyxy"],
            "annotation_roi_is_human_oracle": True,
            "blind_eligible": False,
            "teacher_exposure": evaluation.get("teacher_exposure"),
            "reference_environment": "frozen_ultralytics_pytorch_cpu_result",
            "candidate_backend": args.backend,
            "reference_detections": reference_detections,
            "candidate_detections": candidate_detections,
            "parity": parity,
            "truncation_audit": result["truncation_audit"],
            "timing_ms": result["timing_ms"],
            "quality_status": result["quality_status"],
        }
        rows.append(row)
        rss_samples.append(process.memory_info().rss)

    center_errors = [
        value for row in rows for value in row["parity"]["center_drift_px"]
    ]
    box_errors = [
        value for row in rows
        for value in row["parity"]["box_coordinate_max_abs_px"]
    ]
    score_errors = [
        value for row in rows for value in row["parity"]["confidence_abs_error"]
    ]
    count_mismatch_frames = sum(
        not row["parity"]["counts_equal"] for row in rows
    )
    point_count_mismatch_frames = sum(
        not row["parity"]["point_counts_equal"] for row in rows
    )
    truncation_frames = sum(
        row["truncation_audit"]["truncation_occurred"] for row in rows
    )
    parity_pass = (
        count_mismatch_frames == 0
        and len(center_errors) == sum(
            len(row["reference_detections"]) for row in rows
        )
        and max(center_errors, default=float("inf")) <= PARITY_LIMITS["center_drift_px"]
        and max(box_errors, default=float("inf"))
        <= PARITY_LIMITS["box_coordinate_max_abs_px"]
        and max(score_errors, default=float("inf"))
        <= PARITY_LIMITS["confidence_abs_error"]
        and truncation_frames == 0
    )
    forbidden_imports = sorted(
        name for name in sys.modules
        if name == "torch" or name.startswith("torch.")
        or name == "ultralytics" or name.startswith("ultralytics.")
    )
    if forbidden_imports:
        parity_pass = False

    with (args.output / "per_frame.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as stream:
        for row in rows:
            stream.write(json.dumps(
                row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ) + "\n")
    timing = {
        stage: percentile([
            row["timing_ms"][stage] for row in rows
        ])
        for stage in ("preprocess", "network", "postprocess", "fresh_total")
    }
    summary = {
        "schema": "yolo-point-detector-cpu-parity-smoke-v1",
        "status": "PASS_FIXED_REFERENCE_PARITY" if parity_pass else "FAIL_STOP_NO_TUNING",
        "backend": args.backend,
        "device": "CPU",
        "batch_size": 1,
        "threads": 2,
        "single_backend_process": True,
        "records": 10,
        "warmup_records_excluded": 1,
        "smoke_only": True,
        "formal_latency_eligible": False,
        "autonomous_pipeline": False,
        "annotation_roi_is_human_oracle": True,
        "blind_test": False,
        "teacher_seen_source": True,
        "facelet_iou": None,
        "system_acceptance": None,
        "model_role": detector.manifest["model"]["role"],
        "model_quality_status": detector.manifest["model"]["quality_status"],
        "model_manifest": str(args.manifest.resolve()),
        "model_manifest_sha256": sha256_file(args.manifest),
        "implementation": {
            "runtime_module": str(
                (ROOT / "core/perception/yolo_detector_cpu.py").resolve()
            ),
            "runtime_module_sha256": sha256_file(
                ROOT / "core/perception/yolo_detector_cpu.py"
            ),
            "evaluation_tool": str(Path(__file__).resolve()),
            "evaluation_tool_sha256": sha256_file(Path(__file__).resolve()),
        },
        "reference": {
            "path": str(args.reference.resolve()),
            "sha256": EXPECTED_REFERENCE_SHA256,
            "summary_path": str(REFERENCE_SUMMARY.resolve()),
            "summary_sha256": EXPECTED_REFERENCE_SUMMARY_SHA256,
            "backend": "ultralytics_pytorch_cpu",
            "environment_role": ".venv-perception reference artifact",
        },
        "evaluation_manifest": str(args.evaluation.resolve()),
        "evaluation_manifest_sha256": sha256_file(args.evaluation),
        "images": [
            {
                "sample_id": row["sample_id"],
                "sha256": row["image_sha256"],
                "oracle_roi_xyxy": row["oracle_roi_xyxy"],
            }
            for row in rows
        ],
        "parity_limits_fixed_before_run": PARITY_LIMITS,
        "parity": {
            "count_mismatch_frames": count_mismatch_frames,
            "point_count_mismatch_frames": point_count_mismatch_frames,
            "matched_detection_count": len(center_errors),
            "center_drift_px": percentile(center_errors),
            "box_coordinate_max_abs_px": percentile(box_errors),
            "confidence_abs_error": percentile(score_errors),
            "truncation_frame_count": truncation_frames,
            "threshold_tuning_performed": False,
        },
        "model_load_ms": model_load_ms,
        "timing_ms": timing,
        "rss": {
            "before_load_mib": rss_before / 1024 ** 2,
            "after_load_mib": rss_after_load / 1024 ** 2,
            "sampled_max_mib": max(rss_samples) / 1024 ** 2,
            "scope": "single_backend_process_sampled_RSS_not_OS_peak",
        },
        "runtime": {
            "platform": platform.platform(),
            "python": sys.version,
            "packages": {
                package: metadata.version(package)
                for package in ("numpy", "opencv-python", "psutil", args.backend)
            },
            "environment": {
                key: os.environ.get(key)
                for key in (
                    "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                )
            },
            "torch_or_ultralytics_imports": forbidden_imports,
        },
        "finished_unix_s": time(),
    }
    write_json(args.output / "summary.json", summary)
    products = {}
    for path in sorted(args.output.rglob("*")):
        if path.is_file():
            products[str(path.relative_to(args.output)).replace("\\", "/")] = {
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    write_json(args.output / "artifact_manifest.json", {"products": products})
    print(json.dumps({
        "output": str(args.output.resolve()),
        "status": summary["status"],
        "parity": summary["parity"],
        "timing_ms": timing,
        "rss": summary["rss"],
    }, indent=2, allow_nan=False), flush=True)
    return 0 if parity_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
