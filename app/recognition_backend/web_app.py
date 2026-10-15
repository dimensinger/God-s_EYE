from __future__ import annotations

import argparse
import os
import sys
import threading
import traceback
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request
from flask_cors import CORS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = ROOT.parent / "models"
DEFAULT_SOURCE_DIR = ROOT.parent
SESSIONS_DIR = ROOT / "recognition_backend" / "sessions"
UPLOADS_DIR = ROOT / "recognition_backend" / "uploads"

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024
CORS(app)
sys.path.insert(0, str(ROOT))

jobs: dict[str, dict[str, Any]] = {}
jobs_lock = threading.Lock()


def keypoint_model_path() -> Path:
    models_dir = Path(os.environ.get("INITIAL_STATE_MODELS_DIR", str(DEFAULT_MODELS_DIR)))
    return models_dir / "video_top16/weights/keypoints/neck_mild_fp32.xml"


def segmentation_model_path() -> Path:
    models_dir = Path(os.environ.get("INITIAL_STATE_MODELS_DIR", str(DEFAULT_MODELS_DIR)))
    return models_dir / "segmentation" / "seg_best_edition3.pt"


def source_dir() -> Path:
    return DEFAULT_SOURCE_DIR


def model_status() -> dict[str, Any]:
    keypoint = keypoint_model_path()
    segmentation = segmentation_model_path()
    source = source_dir()
    models = segmentation.parents[1]
    required = (
        'video_top16/weights/locator/detector.xml', 'video_top16/weights/locator/detector.bin',
        'video_top16/weights/keypoints/neck_mild_fp32.xml', 'video_top16/weights/keypoints/neck_mild_fp32.bin',
        'video_top16/library/core.npy', 'video_top16/library/xy.npy', 'video_top16/library/mask.npy',
        'video_top16/library/manifest.json', 'video_top16/adjuster/best.pt',
        'video_top16/native/cube_polish.dll', 'segmentation/seg_best_edition3.pt', 'color/small_color_cnn.onnx',
    )
    missing = [str(models / name) for name in required if not (models / name).is_file()]
    worker = source / '.venv-video/Scripts/python.exe'
    if not worker.is_file():
        missing.append(str(worker))
    legacy_validator = ROOT / 'God-s_EYE-color-aware-solver/core/modules/cube_corrector.py'
    if not legacy_validator.is_file():
        missing.append(str(legacy_validator))
    camera = os.environ.get('INITIAL_STATE_CAMERA_JSON')
    if camera and not Path(camera).is_file():
        missing.append(camera)
    return {
        "source_dir": str(source),
        "source_core_present": (source / "core").exists(),
        "models_dir": str(models),
        "keypoint_model": str(keypoint),
        "keypoint_model_present": keypoint.exists(),
        "segmentation_model": str(segmentation),
        "segmentation_model_present": segmentation.exists(),
        "missing_resources": missing,
        "model_version": "D50-neck-mild-top16-CNN",
        "purpose": "initial_state",
        "beam_search": False,
        "camera_mode": "calibrated" if camera else "estimated_50mm",
    }


def set_job(job_id: str, **updates: Any) -> None:
    with jobs_lock:
        jobs.setdefault(job_id, {}).update(updates)


class RecognitionCancelled(Exception):
    pass


def job_snapshot(job_id: str) -> dict[str, Any] | None:
    with jobs_lock:
        job = jobs.get(job_id)
        return dict(job) if job else None


def is_job_cancelled(job_id: str) -> bool:
    job = job_snapshot(job_id)
    if not job:
        return False
    return bool(job.get("cancel_requested")) or job.get("status") == "canceled"


def ensure_not_cancelled(job_id: str) -> None:
    if is_job_cancelled(job_id):
        raise RecognitionCancelled("已取消导入")


def require_ready_files() -> None:
    status = model_status()
    if status["missing_resources"]:
        raise RuntimeError("状态识别资源缺失: " + ", ".join(status["missing_resources"]))
    if not status["source_core_present"]:
        raise RuntimeError("状态识别核心源码缺失: " + status["source_dir"])


RUNTIME = None
RUNTIME_INIT_LOCK = threading.Lock()


def state_recognizer():
    global RUNTIME
    with RUNTIME_INIT_LOCK:
        if RUNTIME is None:
            from recognition_backend.state_runtime import StateRecognizer
            RUNTIME = StateRecognizer()
    return RUNTIME


def normalize_hexahedron_state(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise RuntimeError("识别结果不是 JSON 对象")

    if isinstance(payload.get("final_state"), dict):
        nested = payload["final_state"].get("hexahedron_state")
        if isinstance(nested, dict):
            return nested

    if isinstance(payload.get("hexahedron_state"), dict):
        return payload["hexahedron_state"]

    state = payload.get("state", payload)
    if isinstance(state, dict) and all(face in state for face in ("U", "R", "F", "D", "L", "B")):
        return {face: state[face] for face in ("U", "R", "F", "D", "L", "B")}

    raise RuntimeError("识别结果缺少 final_state.hexahedron_state 或 U/R/F/D/L/B 状态")


def compute_frame_stride(video_path: Path, requested_stride: Any = None, target_samples: Any = 60) -> dict[str, Any]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()

    try:
        explicit_stride = int(requested_stride) if requested_stride not in (None, "", "auto") else None
    except (TypeError, ValueError):
        explicit_stride = None

    try:
        target = max(1, int(target_samples))
    except (TypeError, ValueError):
        target = 60

    if explicit_stride is not None:
        stride = max(1, explicit_stride)
        mode = "explicit"
    elif total_frames > target:
        stride = max(1, int(total_frames / target))
        mode = "auto-target"
    else:
        stride = 1
        mode = "auto-all"

    estimated_samples = int((total_frames + stride - 1) / stride) if total_frames else None
    return {
        "frame_stride": stride,
        "frame_stride_mode": mode,
        "target_sample_frames": target,
        "estimated_sample_frames": estimated_samples,
        "total_frames": total_frames,
        "fps": fps,
    }


def run_recognition(job_id: str, video_path: Path, requested_stride: Any = None, target_samples: Any = 60) -> None:
    try:
        ensure_not_cancelled(job_id)
        set_job(job_id, status="processing", progress=0.05, message="检查模型和识别源码...")
        require_ready_files()
        ensure_not_cancelled(job_id)

        sampling = compute_frame_stride(video_path, requested_stride, target_samples)
        set_job(job_id, progress=0.18, message="加载新状态识别模型...", **sampling)
        session_id = 'state_' + job_id
        final_state_payload = state_recognizer().recognize(
            video_path, SESSIONS_DIR / session_id, sampling,
            update=lambda **updates: set_job(job_id, **updates),
            check_cancel=lambda: ensure_not_cancelled(job_id),
        )
        ensure_not_cancelled(job_id)

        hexahedron_state = normalize_hexahedron_state(final_state_payload)
        set_job(
            job_id,
            status="done",
            progress=1.0,
            message="分析完成",
            result={
                "session_id": session_id,
                "sampling": sampling,
                "final_state": {
                    "hexahedron_state": hexahedron_state,
                    "raw": final_state_payload,
                },
            },
        )
    except RecognitionCancelled as exc:
        set_job(
            job_id,
            status="canceled",
            progress=0.0,
            message=str(exc) or "已取消导入",
            cancel_requested=True,
        )
    except RuntimeError as exc:
        if str(exc) == "recognition_cancelled":
            set_job(
                job_id,
                status="canceled",
                progress=0.0,
                message="已取消导入",
                cancel_requested=True,
            )
            return
        set_job(
            job_id,
            status="error",
            progress=1.0,
            message=str(exc),
            diagnostics=traceback.format_exc(),
        )
    except Exception as exc:
        set_job(
            job_id,
            status="error",
            progress=1.0,
            message=str(exc),
            diagnostics=traceback.format_exc(),
        )


@app.get("/health")
def health():
    status = model_status()
    return jsonify({
        "ok": not status["missing_resources"] and status["source_core_present"],
        "backend": "recognition",
        **status,
    })


@app.post("/api/process")
def process_video():
    video = request.files.get("video")
    if not video or not video.filename:
        return jsonify({"error": "缺少 video 文件"}), 400
    requested_stride = request.form.get("frame_stride")
    target_samples = request.form.get("target_sample_frames", 60)

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    suffix = Path(video.filename).suffix or ".mp4"
    video_path = UPLOADS_DIR / f"{job_id}{suffix}"
    video.save(video_path)

    set_job(
        job_id,
        status="queued",
        progress=0.0,
        message="已接收视频，等待处理",
        cancel_requested=False,
        video_path=str(video_path),
    )
    worker = threading.Thread(
        target=run_recognition,
        args=(job_id, video_path, requested_stride, target_samples),
        daemon=True,
    )
    worker.start()
    return jsonify({"job_id": job_id})


@app.get("/api/jobs/<job_id>")
def get_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.post("/api/jobs/<job_id>/cancel")
def cancel_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        job.update(
            cancel_requested=True,
            status="canceled",
            progress=0.0,
            message="已取消导入",
        )
        snapshot = dict(job)
    return jsonify(snapshot)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="God's EYE recognition backend")
    parser.add_argument("--host", default=os.environ.get("RECOGNITION_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("RECOGNITION_PORT", "8765")))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app.run(host=args.host, port=args.port, debug=False)
