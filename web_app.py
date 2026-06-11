from __future__ import annotations

import cgi
import json
import mimetypes
import os
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
STATIC_DIR = PROJECT_ROOT / "web_static"
APP_SESSIONS_DIR = PROJECT_ROOT / "app_sessions"
UPLOAD_DIR = APP_SESSIONS_DIR / "uploads"
RESULT_DIR = APP_SESSIONS_DIR / "results"
PREVIEW_DIR = APP_SESSIONS_DIR / "previews"

sys.path.append(str(PROJECT_ROOT))

from core.modules.color_accumulator import TemporalColorAccumulator
from core.modules.detector_yolo import YOLODetector
from core.modules.geometry_solver import PnPGeometrySolver
from core.modules.grid_sampler import StickerGridSampler
from core.modules.quality_selector import FrameQualitySelector
from core.modules.relation_tracker import MultiFaceRelationTracker
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.types import FrameObservation
from core.utils.cube_model import camera_matrix


JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def _job_update(job_id: str, **updates):
    with JOBS_LOCK:
        job = JOBS[job_id]
        job.update(_json_safe(updates))
        job["updated_at"] = time.time()


def _write_preview(frame, job_id: str, name: str):
    job_dir = PREVIEW_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / name
    thumb = frame
    h, w = thumb.shape[:2]
    max_w = 360
    if w > max_w:
        scale = max_w / float(w)
        thumb = cv2.resize(thumb, (max_w, int(h * scale)))
    cv2.imwrite(str(path), thumb)
    return f"/previews/{job_id}/{name}"


def _safe_partial_state(accumulator: TemporalColorAccumulator):
    try:
        state = accumulator.process_current_state()
        return {
            "hexahedron_state": state.get("hexahedron_state"),
            "coverage": state.get("coverage"),
            "completion_checks": state.get("completion_checks"),
            "center_alignment": state.get("center_alignment"),
            "correction_report": state.get("correction_report"),
        }
    except Exception as exc:
        return {"error": str(exc)}


class PipelineRuntime:
    def __init__(self):
        self._lock = threading.Lock()
        self._loaded = False

    def load(self, frame_width: int, frame_height: int):
        with self._lock:
            if self._loaded:
                return

            models_root = WORKSPACE_ROOT / "models" / "models"
            self.detector = YOLODetector(str(models_root / "keypoint_detection" / "keydetection.pt"))
            self.segmenter = YOLOCubeSegmenter(str(models_root / "segmentation" / "seg_best.pt"))
            self.quality = FrameQualitySelector()
            self.tracker = MultiFaceRelationTracker()
            self.K = camera_matrix(frame_width, frame_height)
            self.geometry = PnPGeometrySolver(camera_matrix=self.K)
            self.sampler = StickerGridSampler(K=self.K)
            self._loaded = True


RUNTIME = PipelineRuntime()


def process_video_job(job_id: str, video_path: str, frame_stride: int):
    started_at = time.time()
    try:
        _job_update(job_id, status="loading", message="loading models")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        ret, first_frame = cap.read()
        if not ret:
            raise RuntimeError("Could not read the first frame.")

        height, width = first_frame.shape[:2]
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        RUNTIME.load(width, height)

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        prev_gray = None
        past_centers = []
        accumulator = TemporalColorAccumulator()

        frame_idx = 0
        keyframes = 0
        accepted_frames = 0
        sampled_frames = 0
        l0_rejected = 0
        l0_passed = 0
        l1_rejected = 0
        l1_passed = 0
        l1_single_face_rejected = 0
        l2_processed = 0
        l2_pose_failed = 0
        l2_single_face_skipped = 0
        l2_no_samples = 0
        recent_keyframes = []
        frame_stride = max(1, int(frame_stride))

        _job_update(
            job_id,
            status="processing",
            message="processing video",
            total_frames=total_frames,
            fps=fps,
            frame_stride=frame_stride,
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_stride != 0:
                frame_idx += 1
                continue

            sampled_frames += 1
            if sampled_frames == 1 or sampled_frames % 3 == 0:
                _job_update(
                    job_id,
                    stage="L0",
                    message=f"L0 quality check at frame {frame_idx}",
                    sampled_frames=sampled_frames,
                    processed_frames=frame_idx + 1,
                    progress=((frame_idx + 1) / total_frames) if total_frames else None,
                )

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            obs = FrameObservation(frame_id=frame_idx, image_bgr=frame, image_gray=gray)

            if not RUNTIME.quality.evaluate_level_0(obs, prev_gray):
                l0_rejected += 1
                _job_update(
                    job_id,
                    stage="L0",
                    message=f"L0 rejected frame {frame_idx}: {obs.quality_reason or 'quality gate'}",
                    l0_rejected=l0_rejected,
                    sampled_frames=sampled_frames,
                    processed_frames=frame_idx + 1,
                    progress=((frame_idx + 1) / total_frames) if total_frames else None,
                )
                frame_idx += 1
                continue

            l0_passed += 1
            prev_gray = gray.copy()
            _job_update(
                job_id,
                stage="L1",
                message=f"L1 detector/segmenter at frame {frame_idx}",
                l0_passed=l0_passed,
                sampled_frames=sampled_frames,
                processed_frames=frame_idx + 1,
                progress=((frame_idx + 1) / total_frames) if total_frames else None,
            )
            RUNTIME.detector.process(obs)
            RUNTIME.segmenter.process(obs)

            bbox_conf = 1.0 if obs.cube_bbox is not None else 0.0
            if not RUNTIME.quality.evaluate_level_1(obs, bbox_conf, past_centers) or obs.value_score < 0.3:
                l1_rejected += 1
                _job_update(
                    job_id,
                    stage="L1",
                    message=(
                        f"L1 rejected frame {frame_idx}: "
                        f"{obs.quality_reason or 'quality gate'} "
                        f"value={float(obs.value_score or 0):.2f}"
                    ),
                    l1_rejected=l1_rejected,
                    visible_face_count=obs.visible_face_count,
                    processed_frames=frame_idx + 1,
                    progress=((frame_idx + 1) / total_frames) if total_frames else None,
                )
                frame_idx += 1
                continue

            if (obs.visible_face_count or 0) < 2:
                l1_rejected += 1
                l1_single_face_rejected += 1
                _job_update(
                    job_id,
                    stage="L1",
                    message=f"L1 rejected frame {frame_idx}: single_face_no_pose",
                    l1_rejected=l1_rejected,
                    l1_single_face_rejected=l1_single_face_rejected,
                    visible_face_count=obs.visible_face_count,
                    processed_frames=frame_idx + 1,
                    progress=((frame_idx + 1) / total_frames) if total_frames else None,
                )
                frame_idx += 1
                continue

            l1_passed += 1
            _job_update(
                job_id,
                stage="L2",
                message=f"L2 pose/grid sampling at frame {frame_idx}",
                l1_passed=l1_passed,
                visible_face_count=obs.visible_face_count,
                processed_frames=frame_idx + 1,
                progress=((frame_idx + 1) / total_frames) if total_frames else None,
            )
            if (obs.visible_face_count or 0) < 2:
                l2_single_face_skipped += 1
                _job_update(
                    job_id,
                    stage="L2",
                    message=f"L2 skipped frame {frame_idx}: single_face",
                    l2_single_face_skipped=l2_single_face_skipped,
                    processed_frames=frame_idx + 1,
                    progress=((frame_idx + 1) / total_frames) if total_frames else None,
                )
                frame_idx += 1
                continue

            RUNTIME.geometry.process(obs)
            if obs.rvec is None or obs.tvec is None:
                l2_pose_failed += 1
                _job_update(
                    job_id,
                    stage="L2",
                    message=f"L2 rejected frame {frame_idx}: pose_failed",
                    l2_pose_failed=l2_pose_failed,
                    processed_frames=frame_idx + 1,
                    progress=((frame_idx + 1) / total_frames) if total_frames else None,
                )
                frame_idx += 1
                continue

            RUNTIME.tracker.process(obs)
            RUNTIME.sampler.process(obs)

            sampled_facelets = 0
            if obs.facelet_vis_mask is not None:
                sampled_facelets = int(obs.facelet_vis_mask.sum())
            if sampled_facelets == 0:
                l2_no_samples += 1
                _job_update(
                    job_id,
                    stage="L2",
                    message=f"L2 rejected frame {frame_idx}: no_facelet_samples",
                    l2_no_samples=l2_no_samples,
                    processed_frames=frame_idx + 1,
                    progress=((frame_idx + 1) / total_frames) if total_frames else None,
                )
                frame_idx += 1
                continue

            accumulator.add_observation(obs)
            if obs.centers_2d is not None:
                past_centers.append(obs.centers_2d.copy())
                if len(past_centers) > 5:
                    past_centers.pop(0)

            keyframes += 1
            l2_processed += 1
            accepted_frames = frame_idx + 1
            preview_url = _write_preview(frame, job_id, f"keyframe_{keyframes:04d}.jpg")
            recent_keyframes.append({
                "keyframe": keyframes,
                "frame": frame_idx,
                "grade": obs.grade,
                "value_score": float(obs.value_score or 0.0),
                "visible_faces": obs.visible_face_count,
                "sampled_facelets": sampled_facelets,
                "url": preview_url,
            })
            recent_keyframes = recent_keyframes[-8:]

            partial_state = None
            if keyframes <= 3 or keyframes % 5 == 0:
                partial_state = _safe_partial_state(accumulator)

            if keyframes <= 5 or keyframes % 3 == 0:
                _job_update(
                    job_id,
                    stage="L2",
                    keyframes=keyframes,
                    l2_processed=l2_processed,
                    l2_pose_failed=l2_pose_failed,
                    l2_single_face_skipped=l2_single_face_skipped,
                    l2_no_samples=l2_no_samples,
                    processed_frames=accepted_frames,
                    progress=(accepted_frames / total_frames) if total_frames else None,
                    gate_status=accumulator.last_completion_status,
                    coverage=accumulator.coverage_report(),
                    recent_keyframes=recent_keyframes,
                    partial_state=partial_state,
                    message=f"keyframe {keyframes} at frame {frame_idx}",
                )

            if accumulator.is_complete():
                _job_update(job_id, early_stopped=True, message=f"early stop at frame {frame_idx}")
                break

            frame_idx += 1

        cap.release()

        final_state = accumulator.final_state_data or accumulator.process_current_state()
        converged = bool(
            final_state.get("completion_checks", {}).get("is_complete", False)
        )
        result_payload = {
            "job_id": job_id,
            "video_path": video_path,
            "frame_stride": frame_stride,
            "processed_frames": accepted_frames,
            "keyframes": keyframes,
            "sampled_frames": sampled_frames,
            "l0_passed": l0_passed,
            "l0_rejected": l0_rejected,
            "l1_passed": l1_passed,
            "l1_rejected": l1_rejected,
            "l1_single_face_rejected": l1_single_face_rejected,
            "l2_processed": l2_processed,
            "l2_pose_failed": l2_pose_failed,
            "l2_single_face_skipped": l2_single_face_skipped,
            "l2_no_samples": l2_no_samples,
            "elapsed_seconds": time.time() - started_at,
            "converged": converged,
            "coverage": accumulator.coverage_report(),
            "final_state": final_state,
        }
        result_path = RESULT_DIR / f"{job_id}.json"
        result_path.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        _job_update(
            job_id,
            status="done",
            message="complete" if converged else "finished without convergence",
            result=result_payload,
            result_path=str(result_path),
            keyframes=keyframes,
            sampled_frames=sampled_frames,
            l0_passed=l0_passed,
            l0_rejected=l0_rejected,
            l1_passed=l1_passed,
            l1_rejected=l1_rejected,
            l1_single_face_rejected=l1_single_face_rejected,
            l2_processed=l2_processed,
            l2_pose_failed=l2_pose_failed,
            l2_single_face_skipped=l2_single_face_skipped,
            l2_no_samples=l2_no_samples,
            processed_frames=accepted_frames,
            coverage=accumulator.coverage_report(),
            progress=1.0,
        )
    except Exception as exc:
        _job_update(
            job_id,
            status="error",
            message=str(exc),
            traceback=traceback.format_exc(),
        )


class AppHandler(BaseHTTPRequestHandler):
    server_version = "GodsEyeApp/0.1"

    def log_message(self, fmt, *args):
        print(f"[{self.log_date_time_string()}] {fmt % args}")

    def _send_json(self, payload, status=200):
        body = json.dumps(_json_safe(payload), ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path):
        if not path.exists() or not path.is_file():
            self.send_error(404)
            return

        content = path.read_bytes()
        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            self._send_file(STATIC_DIR / "index.html")
            return

        if path.startswith("/api/jobs/"):
            job_id = path.rsplit("/", 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if job is None:
                self._send_json({"error": "job not found"}, status=404)
                return
            self._send_json(job)
            return

        if path.startswith("/previews/"):
            preview_path = (PREVIEW_DIR / path.replace("/previews/", "", 1)).resolve()
            if PREVIEW_DIR.resolve() in preview_path.parents:
                self._send_file(preview_path)
                return
            self.send_error(403)
            return

        static_path = (STATIC_DIR / path.lstrip("/")).resolve()
        if STATIC_DIR.resolve() in static_path.parents:
            self._send_file(static_path)
            return

        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/process":
            self.send_error(404)
            return

        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self._send_json({"error": "multipart/form-data required"}, status=400)
            return

        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": content_type,
            },
        )

        upload = form["video"] if "video" in form else None
        if upload is None or not getattr(upload, "filename", ""):
            self._send_json({"error": "video file required"}, status=400)
            return

        frame_stride = 5
        if "frame_stride" in form:
            try:
                frame_stride = max(1, int(form["frame_stride"].value))
            except ValueError:
                frame_stride = 5

        job_id = uuid.uuid4().hex[:10]
        safe_name = Path(upload.filename).name or "upload.mp4"
        upload_path = UPLOAD_DIR / f"{job_id}_{safe_name}"
        with upload_path.open("wb") as f:
            while True:
                chunk = upload.file.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)

        with JOBS_LOCK:
            JOBS[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "message": "queued",
                "filename": safe_name,
                "created_at": time.time(),
                "updated_at": time.time(),
                "frame_stride": frame_stride,
                "progress": 0.0,
            }

        worker = threading.Thread(
            target=process_video_job,
            args=(job_id, str(upload_path), frame_stride),
            daemon=True,
        )
        worker.start()

        self._send_json({"job_id": job_id, "status": "queued"})


def main():
    import argparse

    parser = argparse.ArgumentParser(description="God's EYE local upload app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    print(f"God's EYE app running at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
