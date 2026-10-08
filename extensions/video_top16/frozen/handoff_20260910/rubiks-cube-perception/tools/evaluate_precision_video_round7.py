"""Readiness and bounded execution entry point for the P3 video experiment.

The tool refuses to call a video evaluation when the manifest only contains
remote paths or sampled-frame metadata.  This prevents an抽帧 manifest from
being reported as a continuous-video result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.perception.sparse_cube_tracker_round7 import (
    CausalSparseCubeTracker,
    SparseTrackPoint,
)


SCHEMA = "precision-round7-p3-video-assessment-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_video_path(manifest: dict, video: dict, manifest_path: Path,
                        video_root: Path | None) -> Path:
    if video_root is not None:
        relative = video.get("local_relative_path") or Path(str(video["path"])).name
        return (video_root / str(relative)).resolve()
    configured_root = manifest.get("local_video_root")
    if configured_root:
        return (Path(__file__).resolve().parents[1] / str(configured_root)
                / str(video.get("local_relative_path") or Path(str(video["path"])).name)).resolve()
    return Path(str(video["path"]))


def assess(manifest_path: Path, video_root: Path | None = None) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    videos = manifest.get("videos")
    if not isinstance(videos, list) or not videos:
        raise ValueError("video manifest must contain a nonempty videos list")
    rows = []
    missing = []
    short = []
    for video in videos:
        path = _resolve_video_path(manifest, video, manifest_path, video_root)
        exists = path.is_file()
        frame_count = int(video.get("frame_count", 0))
        if not exists:
            missing.append(str(path))
        if frame_count < 300:
            short.append({"video_id": video.get("video_id"), "frame_count": frame_count})
        rows.append({
            "video_id": video.get("video_id"),
            "path": str(path),
            "exists_in_current_workspace": exists,
            "frame_count_from_manifest": frame_count,
            "fps_from_manifest": video.get("fps"),
            "continuous_frames_verified": False,
            "expected_sha256": video.get("sha256"),
            "actual_sha256": _sha256(path) if exists else None,
        })
        if exists and video.get("sha256") and rows[-1]["actual_sha256"] != video["sha256"]:
            missing.append(f"HASH_MISMATCH:{path}")
    if missing:
        decision = "INPUT_MISSING"
        reason = "Video bytes are missing or their SHA-256 does not match the frozen manifest."
    elif short:
        decision = "COVERAGE_INCOMPLETE"
        reason = "At least one supplied clip is shorter than the 300-frame target; retain its real length and report the gap."
    else:
        decision = "READY_FOR_EXECUTION"
        reason = "All video files are locally readable and meet the minimum clip-length check; execution is intentionally separate."
    return {
        "schema": SCHEMA,
        "decision": decision,
        "reason": reason,
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "video_count": len(rows),
        "missing_paths": missing,
        "short_clips": short,
        "videos": rows,
        "quality": "UNVERIFIED",
        "timing": "NOT_STARTED",
        "gt": "NOT_AVAILABLE_IN_CURRENT_LOCAL_PACK",
    }


def _seed_texture_points(frame: np.ndarray, maximum: int = 32) -> tuple[SparseTrackPoint, ...]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(
        gray, maxCorners=maximum, qualityLevel=0.01, minDistance=12,
        blockSize=7, useHarrisDetector=False,
    )
    if corners is None:
        return ()
    return tuple(
        SparseTrackPoint(f"texture:{index}", (float(point[0][0]), float(point[0][1])), "texture")
        for index, point in enumerate(corners)
    )


class _SemanticBootstrapper:
    """Load only the existing keypoint detector for a real-video seed."""

    def __init__(self, model_path: Path, confidence: float = 0.25,
                 image_size: int = 1024):
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("artifacts/precision_round7").resolve()))
        from ultralytics import YOLO
        self.model = YOLO(str(model_path))
        self.confidence = float(confidence)
        self.image_size = int(image_size)

    def detect(self, frame: np.ndarray, frame_index: int) -> tuple[SparseTrackPoint, ...]:
        prediction = self.model.predict(
            frame, imgsz=self.image_size, conf=self.confidence,
            device="cpu", verbose=False,
        )[0]
        names = prediction.names
        boxes = prediction.boxes.xyxy.detach().cpu().numpy()
        labels = prediction.boxes.cls.detach().cpu().numpy().astype(int)
        confidence = prediction.boxes.conf.detach().cpu().numpy()
        names_lower = [str(names[int(label)]).lower() for label in labels]
        cube_indices = [index for index, name in enumerate(names_lower) if name == "cube"]
        cube_box = None
        if cube_indices:
            cube_box = boxes[max(cube_indices, key=lambda index: float(confidence[index]))]
        points = []
        for index, name in enumerate(names_lower):
            if name not in ("vertex", "center"):
                continue
            xy = (boxes[index, :2] + boxes[index, 2:]) / 2.0
            if cube_box is not None:
                x1, y1, x2, y2 = cube_box
                margin = 0.04 * max(x2 - x1, y2 - y1)
                if not (x1 - margin <= xy[0] <= x2 + margin and
                        y1 - margin <= xy[1] <= y2 + margin):
                    continue
            points.append(SparseTrackPoint(
                f"{name}:{frame_index}:{len(points)}",
                (float(xy[0]), float(xy[1])), name,
            ))
        return tuple(points[:32])
def _percentiles(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "p50_ms": float(np.percentile(array, 50)),
        "p95_ms": float(np.percentile(array, 95)),
        "max_ms": float(np.max(array)),
    }


from tools.precision_video_replay_v2 import run_lk_replay, main

if __name__ == "__main__":
    raise SystemExit(main())
