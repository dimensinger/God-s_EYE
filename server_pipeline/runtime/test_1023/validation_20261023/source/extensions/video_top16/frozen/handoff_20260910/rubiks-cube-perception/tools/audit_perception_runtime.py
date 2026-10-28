"""Generate the P0 static runtime/resource audit without loading either model.

The output is deliberately split into environment, resources, runtime contracts,
and missing inputs so later stages can block only on inputs they actually need.
This script also creates a recovery archive of non-committed source, documents,
and frozen mathematical templates while excluding environments and media.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import winreg
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts" / "baseline" / "p0_static_20260911"
PERCEPTION_PYTHON = ROOT / ".venv-perception" / "Scripts" / "python.exe"
NUMERIC_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"

PACKAGES = (
    "numpy", "scipy", "opencv-python", "av", "torch", "torchvision",
    "ultralytics", "onnx", "onnxruntime", "openvino", "mediapipe", "psutil",
)


def run(command: list[str], *, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        command, cwd=ROOT, capture_output=True, text=text, check=False,
    )


def git(*args: str) -> str:
    result = run(["git", *args])
    return result.stdout.strip() if result.returncode == 0 else ""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def line_of(path: Path, needle: str) -> int | None:
    if not path.exists():
        return None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if needle in line:
            return number
    return None


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def python_inventory(executable: Path) -> dict[str, Any]:
    if not executable.exists():
        return {"status": "MISSING", "executable": str(executable)}
    code = (
        "import importlib.metadata as m,json,platform,sys;"
        "names=" + repr(list(PACKAGES)) + ";"
        "d={x.metadata.get('Name','').lower().replace('_','-'):x.version "
        "for x in m.distributions()};"
        "print(json.dumps({'python':sys.version,'platform':platform.platform(),"
        "'packages':{n:d.get(n) for n in names}}))"
    )
    metadata = run([str(executable), "-c", code])
    check = run([str(executable), "-m", "pip", "check"])
    freeze = run([str(executable), "-m", "pip", "freeze"])
    if metadata.returncode:
        return {
            "status": "BROKEN",
            "executable": str(executable),
            "error": metadata.stderr.strip(),
        }
    value = json.loads(metadata.stdout)
    value.update({
        "status": "READY" if check.returncode == 0 else "BROKEN_REQUIREMENTS",
        "executable": str(executable),
        "pip_check": check.stdout.strip() or check.stderr.strip(),
        "freeze": sorted(line for line in freeze.stdout.splitlines() if line.strip()),
    })
    return value


def windows_host() -> dict[str, Any]:
    cpu_model = None
    nominal_mhz = None
    build = platform.version()
    display_version = None
    edition = None
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            cpu_model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
            nominal_mhz = int(winreg.QueryValueEx(key, "~MHz")[0])
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SOFTWARE\Microsoft\Windows NT\CurrentVersion",
        ) as key:
            build = str(winreg.QueryValueEx(key, "CurrentBuild")[0])
            display_version = str(winreg.QueryValueEx(key, "DisplayVersion")[0])
            edition = str(winreg.QueryValueEx(key, "EditionID")[0])
    except OSError:
        pass

    physical_cores = None
    try:
        required = ctypes.c_ulong(0)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetLogicalProcessorInformationEx(0, None, ctypes.byref(required))
        buffer = ctypes.create_string_buffer(required.value)
        if kernel.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(required)):
            offset = 0
            count = 0
            while offset < required.value:
                relation = int.from_bytes(buffer[offset:offset + 4], "little")
                size = int.from_bytes(buffer[offset + 4:offset + 8], "little")
                if not size:
                    break
                if relation == 0:
                    count += 1
                offset += size
            physical_cores = count or None
    except (AttributeError, OSError, ValueError):
        pass

    installed_bytes = None
    usable_bytes = None
    try:
        installed_kib = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(installed_kib)):
            installed_bytes = int(installed_kib.value) * 1024

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        memory = MemoryStatus()
        memory.dwLength = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            usable_bytes = int(memory.ullTotalPhys)
    except (AttributeError, OSError):
        pass

    return {
        "cpu": {
            "model": cpu_model or platform.processor() or "UNKNOWN",
            "physical_cores": physical_cores,
            "logical_processors": os.cpu_count(),
            "nominal_mhz_registry": nominal_mhz,
            "architecture": platform.machine(),
            "instruction_extensions": "NOT_AUDITED",
        },
        "memory": {
            "installed_bytes": installed_bytes,
            "os_usable_physical_bytes": usable_bytes,
            "channel_configuration": "NOT_AUDITED",
        },
        "os": {
            "system": platform.system(), "release": platform.release(),
            "build": build, "display_version": display_version,
            "edition": edition, "architecture": platform.machine(),
        },
    }


def resource(
    resource_id: str,
    path: str,
    *,
    kind: str,
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
    remote_path: str | None = None,
    absent_status: str = "MISSING_LOCAL",
) -> dict[str, Any]:
    full = ROOT / path
    item: dict[str, Any] = {
        "id": resource_id, "kind": kind, "local_path": path,
        "remote_path": remote_path, "exists": full.is_file(),
        "expected_bytes": expected_bytes, "expected_sha256": expected_sha256,
    }
    if not full.is_file():
        item["status"] = absent_status
        return item
    item["bytes"] = full.stat().st_size
    item["sha256"] = sha256(full)
    if expected_sha256:
        item["status"] = (
            "LOCAL_VERIFIED_SHA256"
            if item["sha256"].lower() == expected_sha256.lower()
            else "LOCAL_HASH_MISMATCH"
        )
    elif expected_bytes is not None:
        item["status"] = (
            "LOCAL_PRESENT_SIZE_MATCH" if item["bytes"] == expected_bytes
            else "LOCAL_SIZE_MISMATCH"
        )
    else:
        item["status"] = "LOCAL_PRESENT_SHA_RECORDED"
    return item


def build_resource_manifest(generated_at: str) -> dict[str, Any]:
    items = [
        resource(
            "keypoint_pt", "external/remote_godseye_v1/models/cp_detect_v6.pt",
            kind="model_weight", expected_bytes=50_744_000,
            expected_sha256="d9a957e4daf750108e5710cf63a88658a2fd8b7d9f662a0f370d9e6051cb493a",
            remote_path="/home/AI_code/GodsEye_v1/models/cp_detect_v6.pt",
        ),
        resource(
            "mask_pt", "external/remote_godseye_v1/models/seg_best_edition3.pt",
            kind="model_weight", expected_bytes=6_078_564,
            expected_sha256="ebdcebe62555f602829a77fac9e00748e112438f815ee94f0733e5974c8d43e7",
            remote_path="/home/AI_code/GodsEye_v1/models/seg_best_edition3.pt",
        ),
        resource(
            "validation_1", "external/remote_godseye_v1/validation_videos/validation_1.mp4",
            kind="representative_video", expected_bytes=70_618_165,
            expected_sha256="83667e4c82a318c2669543a4ddb472cbcc4d585ac3a75345c3a70c268710a858",
            remote_path="/home/AI_code/GodsEye_v1/validation_videos/validation_1.mp4",
        ),
        resource(
            "v11_entry", "external/remote_godseye_v1/source/v11_1/integrated_video.py",
            kind="source", remote_path="/home/AI_code/GodsEye_v1/pnp_color/v11_1/integrated_video.py",
        ),
        resource(
            "v11_perception", "external/remote_godseye_v1/source/v11_1/perception.py",
            kind="source", remote_path="/home/AI_code/GodsEye_v1/pnp_color/v11_1/perception.py",
        ),
        resource(
            "historical_camera_validation_1",
            "external/remote_godseye_v1/records/validation_1/camera_model.json",
            kind="historical_self_calibration",
        ),
        resource(
            "historical_batch_summary", "external/remote_godseye_v1/records/batch_summary.json",
            kind="historical_result",
        ),
        resource(
            "openvino_export_manifest",
            "artifacts/vision_cpu/exports_fp32_20260911_01/manifest.json",
            kind="generated_export_manifest",
        ),
        resource(
            "smoke_summary", "artifacts/vision_cpu/baseline_smoke_20260911_02/summary.json",
            kind="diagnostic_smoke_result",
        ),
    ]
    for index, (size, frames, fps, width, height) in enumerate([
        (20_462_237, 739, 60, 1080, 1920),
        (124_221_272, 4477, 60, 1080, 1920),
        (14_814_189, 430, 30, 1080, 1920),
        (16_147_565, 454, 30, 1080, 1920),
    ], 2):
        item = resource(
            f"validation_{index}",
            f"external/remote_godseye_v1/validation_videos/validation_{index}.mp4",
            kind="representative_video", expected_bytes=size,
            remote_path=f"/home/AI_code/GodsEye_v1/validation_videos/validation_{index}.mp4",
            absent_status="REMOTE_VERIFIED_NOT_SYNCED",
        )
        item["remote_manifest_metadata"] = {
            "frames": frames, "fps_approx": fps, "width": width, "height": height,
        }
        items.append(item)
    items.extend([
        {
            "id": "real_point_dataset", "kind": "dataset", "local_path": None,
            "remote_path": "/alma2/YOLO_Dataset_v6_real_mix", "status": "REMOTE_VERIFIED_NOT_SYNCED",
            "real_images": 3059, "train": 2759, "val": 300,
        },
        {
            "id": "raw_labelme_points", "kind": "dataset_archive", "local_path": None,
            "remote_path": "/alma2/GodsEye_YOLOp2_real/real.zip",
            "status": "REMOTE_VERIFIED_NOT_SYNCED", "manual_point_images": 2607,
        },
        {
            "id": "v11_camera_calibration_module", "kind": "source_dependency",
            "local_path": "external/remote_godseye_v1/source/camera_calibration.py",
            "remote_path": "/home/AI_code/GodsEye_v1/pnp_color/camera_calibration.py",
            "status": "REMOTE_REQUIRED_NOT_SYNCED",
        },
        {
            "id": "v11_color_package", "kind": "source_dependency",
            "local_path": "external/remote_godseye_v1/source/v11_color",
            "remote_path": "/home/AI_code/GodsEye_v1/pnp_color/v11_color",
            "status": "REMOTE_REQUIRED_NOT_SYNCED",
        },
    ])
    return {
        "schema_version": 1, "generated_at_utc": generated_at,
        "status_definitions": {
            "LOCAL_VERIFIED_SHA256": "Local bytes match the independently recorded digest.",
            "LOCAL_PRESENT_SHA_RECORDED": "Local file exists; this audit records its digest.",
            "REMOTE_VERIFIED_NOT_SYNCED": "Prior read-only audit proved the remote item exists; no local copy yet.",
            "REMOTE_REQUIRED_NOT_SYNCED": "Required by the copied entry point but outside the copied source subset.",
        },
        "items": items,
        "model_facts": {
            "keypoint": {
                "family": "custom YOLOv8m-P2 detect", "fused_parameters": 25_035_068,
                "classes": ["cube", "center", "vertex"], "checkpoint_imgsz": 1024,
                "observed_tensor_shape_1920x1080": [1, 3, 576, 1024],
            },
            "mask": {
                "family": "YOLO11n-seg", "fused_layers": 114,
                "fused_parameters": 2_834_763, "checkpoint_imgsz": 1280,
                "observed_tensor_shape_1920x1080": [1, 3, 736, 1280],
                "checkpoint_training_data": "/home/AI_code/Tiancheng_Yang/data/YOLO_segmentation2/data_edition3_split.yaml",
            },
        },
        "source_of_remote_facts": "doc/remote_resources_and_gt_audit_20260911.md",
    }


def build_runtime_audit(generated_at: str) -> dict[str, Any]:
    local_detector = ROOT / "core/modules/detector_yolo.py"
    local_segmenter = ROOT / "core/modules/segmenter_hand.py"
    local_run = ROOT / "run.py"
    remote_entry = ROOT / "external/remote_godseye_v1/source/v11_1/integrated_video.py"
    remote_perception = ROOT / "external/remote_godseye_v1/source/v11_1/perception.py"
    remote_contracts = ROOT / "external/remote_godseye_v1/source/v11_1/contracts.py"
    local_focal = 1080 * 13.0 / 24.0
    historical_focal = 1597.954003127487
    return {
        "schema_version": 1, "generated_at_utc": generated_at,
        "entry_points": {
            "local_legacy": {
                "path": "run.py", "default_device": "mps", "default_batch": 8,
                "status": "STATICALLY_BLOCKED",
                "blockers": [
                    {
                        "id": "PROCESS_BATCH_INTERFACE_MISMATCH",
                        "caller_lines": [
                            line_of(local_run, "detector.process_batch(obs_list)"),
                            line_of(local_run, "segmenter.process_batch(obs_list)"),
                        ],
                        "fact": "Both concrete wrappers and base interfaces expose process(), not process_batch().",
                    },
                    {
                        "id": "WINDOWS_DEFAULT_DEVICE_INVALID",
                        "line": line_of(local_run, 'parser.add_argument("--device", default="mps"'),
                    },
                    {
                        "id": "DEFAULT_MODEL_PATHS_ABSENT",
                        "paths": [
                            "models/keypoint_detection/keydetection.pt",
                            "models/segmentation/seg_best.pt",
                        ],
                        "remedy": "Use the explicit synchronized canonical paths; do not copy Linux symlinks.",
                    },
                    {
                        "id": "OPTIONAL_REVIEW_IMPORT_ABSENT",
                        "line": line_of(local_run, "from scripts.review import create_review_callback"),
                        "bypass": "--no-review",
                    },
                ],
            },
            "copied_remote_v11": {
                "path": relative(remote_entry), "working_directory_contract": "pnp_color",
                "module_command": "python -m v11_1.integrated_video",
                "default_device": None, "batch_contract": "frame-at-a-time inside video scheduler",
                "status": "STATICALLY_BLOCKED_IN_COPIED_SUBSET",
                "missing_companion_imports": ["camera_calibration", "v11_color"],
            },
        },
        "wrapper_comparison": [
            {
                "field": "device_and_imgsz",
                "local": "Constructor accepts device/imgsz but stores neither and passes neither to inference.",
                "v11": "Stores device and passes conf/device; does not explicitly pass imgsz/half/rect.",
                "evidence": {
                    "local_detector_constructor": line_of(local_detector, "def __init__("),
                    "local_detector_predict": line_of(local_detector, "results = self._model("),
                    "v11_predict": line_of(remote_perception, "prediction = self.keypoint_model.predict("),
                },
            },
            {
                "field": "landmark_metadata",
                "local": "Writes only point centres; confidence and box size are discarded from FrameObservation.",
                "v11": "Preserves confidence and box size for both landmark classes and deduplicates by box scale.",
            },
            {
                "field": "cube_bbox",
                "local": "integer (x,y,w,h), highest-confidence cube only",
                "v11": "float (x1,y1,x2,y2), ranks cube boxes using contained landmarks/clipping/motion/confidence",
            },
            {
                "field": "mask_instance",
                "local": "highest-confidence segmentation instance, independent of detector cube",
                "v11": "detector-bbox IoU plus confidence chooses segmentation instance",
            },
            {
                "field": "mask_contract",
                "local": "one uint8 original-size cube_mask, 0/255",
                "v11": "three original-size bool masks: raw, support and coarse",
            },
        ],
        "coordinate_contract": {
            "common_camera_coordinates": "OpenCV +X right, +Y down, +Z forward; rvec/tvec map object to camera.",
            "landmark_pixel_order": "(x,y) in original image pixel coordinates",
            "image": "BGR HxWx3 uint8",
            "local_bbox": "(x_min,y_min,width,height)",
            "v11_bbox": "(x1,y1,x2,y2)",
            "transform_trace": "MISSING: neither path records ROI/network scale/padding matrices for round-trip audit.",
            "runtime_verification_required": "original->network->original round trip <= 1e-3 px",
        },
        "geometry_and_calibration": {
            "local": {
                "edge_length_model_units": 3.0,
                "axes": "+X=F/green,+Y=R/red,+Z=U/white",
                "positive_face_angle": "clockwise via negative right-hand rotation",
                "facelet_color_roi_half": 0.45,
                "facelet_full_boundary_half": 0.5,
                "projection_distortion": None,
            },
            "v11": {
                "edge_length_model_units": 1.0, "cubie_gap_ratio": 0.035,
                "axes": "geometric +/-X,+/-Y,+/-Z; no color identity in Layer enum",
                "positive_layer_angle": "right-hand rule",
                "projection_distortion": "CameraModel.dist_coeffs",
            },
            "adapter_rules": [
                "Scale t consistently by 3 when converting V11 edge-1 poses to local edge-3 units.",
                "Map geometric layers to physical/color identities explicitly.",
                "Negate/verify layer angle signs where local positive-face clockwise convention meets V11 right-hand convention.",
                "Do not use local 0.45 color ROI as full facelet IoU GT boundary.",
            ],
            "local_1920x1080_heuristic_K": {
                "fx": local_focal, "fy": local_focal, "cx": 960.0, "cy": 540.0,
                "source": "run.py focal_mm=13,sensor_h_mm=24",
            },
            "historical_validation_1_self_calibration_K": {
                "fx": historical_focal, "fy": historical_focal, "cx": 960.0, "cy": 540.0,
                "dist_coeffs": None, "independent_gt": False,
                "focal_ratio_to_local_heuristic": historical_focal / local_focal,
            },
        },
        "source_hashes": {
            relative(path): sha256(path)
            for path in (local_run, local_detector, local_segmenter, remote_entry, remote_perception, remote_contracts)
            if path.exists()
        },
    }


def build_missing_inputs(generated_at: str, environment: dict[str, Any]) -> dict[str, Any]:
    perception_ready = environment["python_environments"]["perception"]["status"] == "READY"
    return {
        "schema_version": 1, "generated_at_utc": generated_at,
        "summary": {
            "package_environment_ready": perception_ready,
            "legacy_entry_static_blockers": 4,
            "copied_v11_companion_sources_not_synced": 2,
            "strict_real_g4_gt_missing": True,
        },
        "items": [
            {
                "id": "v11_companion_sources", "state": "REMOTE_REQUIRED_NOT_SYNCED",
                "blocks": ["direct_v11_integrated_replay"], "human_required": False,
                "detail": "camera_calibration and v11_color are imported by integrated_video.py but absent from the copied subset.",
            },
            {
                "id": "legacy_process_batch_contract", "state": "CODE_FIX_REQUIRED",
                "blocks": ["legacy_run_py_preprocess"], "human_required": False,
            },
            {
                "id": "explicit_network_transform_log", "state": "IMPLEMENTATION_REQUIRED",
                "blocks": ["G0_metric_coordinate_roundtrip"], "human_required": False,
            },
            {
                "id": "independent_camera_calibration", "state": "MISSING_INDEPENDENT_GT",
                "blocks": ["formal_real_pose_accuracy", "formal_80_degree_gate"],
                "human_required": "capture_or_verify_only_if_existing_material_cannot_resolve_it",
                "detail": "validation_1 self-calibration is a starting point; validation_2-5 have null K.",
            },
            {
                "id": "visible_cube_mask_gt", "state": "MISSING_TRUE_INPUT",
                "blocks": ["formal_mask_accuracy", "formal_system_G4"],
                "human_required": "small independent subset verification",
            },
            {
                "id": "facelet_polygon_identity_and_view_gt", "state": "MISSING_TRUE_INPUT",
                "blocks": ["strict_per_facelet_iou", "GT_80_degree_exemption"],
                "human_required": "small independent subset verification",
            },
            {
                "id": "old_452_point_label_provenance", "state": "REMOTE_AUDIT_PENDING",
                "blocks": ["using_old_452_in_blind_evaluation"], "human_required": False,
            },
            {
                "id": "metric_cube_edge_length", "state": "OPTIONAL_MISSING",
                "blocks": ["translation_in_mm_or_cm_only"], "human_required": "one measurement per physical cube type",
                "does_not_block": ["2D_projection_IoU", "80_degree_view_angle", "normalized_pose"],
            },
            {
                "id": "segmentation_training_labels", "state": "REMOTE_LOCATION_TO_AUDIT",
                "remote_candidate": "/home/AI_code/Tiancheng_Yang/data/YOLO_segmentation2/data_edition3_split.yaml",
                "blocks": ["deciding_how_much_new_mask_annotation_is_needed"], "human_required": False,
            },
        ],
        "not_missing": [
            "both custom PT weights (local SHA verified)",
            "one representative 1920x1080 video (local SHA verified)",
            "V11.1 core source subset and historical validation_1 records",
            "3059 real keypoint labels remotely verified; 2607 retain raw manual point coordinates",
            "isolated perception environment and FP32 ONNX/OpenVINO exports",
        ],
        "data_warning": "The old image-random validation split leaks video sources; regroup by video and keep a teacher-unseen blind test source.",
    }


def snapshot_worktree(output: Path, generated_at: str) -> dict[str, Any]:
    snapshot_dir = output / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    archive = snapshot_dir / "worktree_recovery_20260911.zip"
    tracked = set(git("diff", "--name-only", "--diff-filter=ACMRTUXB", "HEAD").splitlines())
    untracked = set(git("ls-files", "--others", "--exclude-standard").splitlines())
    allowed = {
        ".py", ".jl", ".c", ".h", ".md", ".json", ".toml", ".txt",
        ".yaml", ".yml", ".npz", ".npy", ".ps1", ".bat", ".sh",
    }
    excluded_prefixes = (".venv/", ".venv-perception/", "artifacts/")
    excluded_suffixes = {".pt", ".onnx", ".xml", ".bin", ".mp4", ".mov", ".png", ".jpg", ".jpeg", ".dll", ".pdb", ".lib"}
    selected: list[str] = []
    for raw in sorted(tracked | untracked):
        name = raw.replace("\\", "/")
        path = ROOT / name
        if not path.is_file() or name.startswith(excluded_prefixes):
            continue
        if path.suffix.lower() in excluded_suffixes:
            continue
        if name in tracked or path.suffix.lower() in allowed or path.name == ".gitignore":
            selected.append(name)

    entries = []
    payloads: dict[str, bytes] = {}
    for name in selected:
        data = (ROOT / name).read_bytes()
        payloads[name] = data
        entries.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    patch_result = run(["git", "diff", "--binary", "HEAD"], text=False)
    tracked_patch = patch_result.stdout if patch_result.returncode == 0 else b""
    internal_manifest = {
        "schema_version": 1, "generated_at_utc": generated_at,
        "base_commit": git("rev-parse", "HEAD"), "entries": entries,
        "restore_note": "Checkout base_commit, apply tracked_changes.patch, then restore archived paths.",
    }
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("SNAPSHOT_MANIFEST.json", json.dumps(internal_manifest, ensure_ascii=False, indent=2))
        zf.writestr("tracked_changes.patch", tracked_patch)
        for name, data in payloads.items():
            zf.writestr(f"files/{name}", data)
    result = {
        "schema_version": 1, "generated_at_utc": generated_at,
        "archive": relative(archive), "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256(archive), "base_commit": git("rev-parse", "HEAD"),
        "file_count": len(entries), "files": entries,
        "excluded": ["virtual environments", "model weights/exports", "videos/images", "derived native binaries", "artifacts"],
    }
    json_write(output / "worktree_snapshot_manifest.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    generated_at = datetime.now(timezone.utc).isoformat()
    numeric = python_inventory(NUMERIC_PYTHON)
    perception = python_inventory(PERCEPTION_PYTHON)
    environment = {
        "schema_version": 1, "generated_at_utc": generated_at,
        "audit_kind": "P0_STATIC_NO_MODEL_LOAD",
        "acceptance_target": {
            "id": "current_notebook_cpu", "device": "cpu", "batch": 1,
            "initial_thread_sweep": [1, 2, 4],
            "note": "Thread sweep is tuning on this host, not emulation of another machine.",
        },
        "host": windows_host(),
        "benchmark_state": {
            "power_mode": "MUST_CAPTURE_PER_RUN", "thermal_state": "MUST_CAPTURE_PER_RUN",
            "gpu_hardware_inventory": "OUT_OF_SCOPE; acceptance backend is CPU",
        },
        "repository": {
            "root": str(ROOT), "branch": git("branch", "--show-current"),
            "head": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain=v1")),
        },
        "python_environments": {"numeric": numeric, "perception": perception},
        "isolation": {
            "numeric_environment_unchanged": True,
            "root_requirement_conflict": "numeric OpenCV 4.7 vs root requirement >=4.8",
            "remote_requirement_conflict": "numeric NumPy/OpenCV are below copied V11 lower bounds",
        },
        "runtime_readiness": {
            "perception_packages": perception.get("status"),
            "pip_check": perception.get("pip_check"),
            "models_loaded_by_this_audit": False,
            "formal_baseline": "NOT_RUN_BY_THIS_STATIC_AUDIT",
            "diagnostic_smoke": "SMOKE_NOT_ACCEPTANCE; see artifacts/vision_cpu/baseline_smoke_20260911_02/summary.json",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    json_write(output / "environment.json", environment)
    (output / "perception_environment_lock.txt").write_text(
        "\n".join(perception.get("freeze", [])) + "\n", encoding="utf-8",
    )
    json_write(output / "resource_manifest.json", build_resource_manifest(generated_at))
    json_write(output / "runtime_contract_audit.json", build_runtime_audit(generated_at))
    json_write(output / "missing_inputs.json", build_missing_inputs(generated_at, environment))
    snapshot = snapshot_worktree(output, generated_at)
    summary = {
        "output": str(output), "environment": environment["runtime_readiness"],
        "snapshot": {key: snapshot[key] for key in ("archive", "archive_bytes", "archive_sha256", "file_count")},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
