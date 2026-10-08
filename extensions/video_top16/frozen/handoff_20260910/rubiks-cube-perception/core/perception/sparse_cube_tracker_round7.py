"""Causal sparse optical-flow evidence for the round-7 video experiment.

This module deliberately does not invent cube identities or convert arbitrary
texture corners into semantic keypoints.  A caller supplies stable semantic
points from a detector/pose measurement; this class only carries their IDs and
roles through one previous-to-current frame Lucas--Kanade update.  A later
geometry layer may provide predicted positions for an explicit consistency
check.  No future frame, offline smoothing, or ground truth is read.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class SparseTrackerConfig:
    """Frozen V1 optical-flow contract from the precision plan."""

    window_size: tuple[int, int] = (21, 21)
    max_level: int = 2
    max_iterations: int = 20
    epsilon: float = 0.01
    max_points: int = 32
    forward_backward_threshold_px: float = 1.5
    minimum_points: int = 4
    minimum_texture_response: float = 1e-6
    geometry_residual_threshold_px: float = 6.0
    max_prediction_age_ms: float = 100.0
    texture_radius_px: int = 3
    flow_region: str = "full"
    roi_padding_px: int = 128

    def __post_init__(self):
        if self.flow_region not in ("full", "local"):
            raise ValueError("flow_region must be full or local")
        if type(self.roi_padding_px) is not int or self.roi_padding_px < 96:
            raise ValueError("roi_padding_px must be an integer >=96")
        if self.window_size != (21, 21):
            raise ValueError("window_size is frozen at (21, 21)")
        if self.max_level != 2 or self.max_iterations != 20:
            raise ValueError("max_level=2 and max_iterations=20 are frozen")
        if not math.isfinite(float(self.epsilon)) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if isinstance(self.max_points, bool) or not 1 <= int(self.max_points) <= 32:
            raise ValueError("max_points must be in [1, 32]")
        if isinstance(self.minimum_points, bool) or not 1 <= int(self.minimum_points) <= self.max_points:
            raise ValueError("minimum_points must be in [1, max_points]")
        for name in (
            "forward_backward_threshold_px",
            "minimum_texture_response",
            "geometry_residual_threshold_px",
            "max_prediction_age_ms",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if isinstance(self.texture_radius_px, bool) or int(self.texture_radius_px) < 1:
            raise ValueError("texture_radius_px must be a positive integer")


@dataclass(frozen=True)
class SparseTrackPoint:
    """A detector-owned point that may be carried by optical flow."""

    point_id: str
    xy: tuple[float, float]
    role: str
    stable: bool = True

    def __post_init__(self):
        if not self.point_id:
            raise ValueError("point_id must be non-empty")
        if self.role not in ("vertex", "center", "edge", "texture"):
            raise ValueError("role must be vertex, center or edge")
        xy = tuple(float(value) for value in self.xy)
        if len(xy) != 2 or not all(math.isfinite(value) for value in xy):
            raise ValueError("xy must contain two finite values")
        object.__setattr__(self, "xy", xy)


@dataclass(frozen=True)
class SparseTrackedPoint:
    point_id: str
    xy: tuple[float, float]
    role: str
    forward_backward_error_px: float
    texture_response: float
    geometry_error_px: float | None


@dataclass(frozen=True)
class SparseTrackReport:
    status: str
    points: tuple[SparseTrackedPoint, ...]
    attempted_count: int
    tracked_count: int
    timestamp_s: float
    measurement_age_ms: float | None
    reason: str
    used_current_measurement: bool = False


def _gray_uint8(frame: np.ndarray) -> np.ndarray:
    image = np.asarray(frame)
    if image.dtype != np.uint8:
        raise ValueError("frame must be uint8")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("frame must be HxW or HxWx3 BGR uint8")
    if gray.shape[0] < 32 or gray.shape[1] < 32:
        raise ValueError("frame is too small for the frozen LK window")
    return np.ascontiguousarray(gray)


class CausalSparseCubeTracker:
    """Track supplied semantic points from the immediately previous frame."""

    def __init__(self, config: SparseTrackerConfig = SparseTrackerConfig()):
        self.config = config
        self._gray: np.ndarray | None = None
        self._points: tuple[SparseTrackPoint, ...] = ()
        self._timestamp_s: float | None = None
        self._last_measurement_timestamp_s: float | None = None
        self.last_flow_audit: dict = {}

    @property
    def initialized(self) -> bool:
        return self._gray is not None and bool(self._points)

    def reset(self) -> None:
        self._gray = None
        self._points = ()
        self._timestamp_s = None
        self._last_measurement_timestamp_s = None

    def ingest_measurement(
            self, frame: np.ndarray, timestamp_s: float,
            points: Sequence[SparseTrackPoint], *,
            replace_current: bool = False) -> SparseTrackReport:
        """Install a current detector measurement and clear flow age."""
        gray = _gray_uint8(frame)
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp_s must be finite")
        if self._timestamp_s is not None:
            if timestamp < self._timestamp_s:
                raise ValueError("timestamps must increase causally")
            if timestamp == self._timestamp_s and not replace_current:
                raise ValueError("same-timestamp measurement requires replace_current=True")
        unique = {}
        for point in points:
            if not isinstance(point, SparseTrackPoint):
                raise TypeError("points must contain SparseTrackPoint values")
            if point.point_id in unique:
                raise ValueError("point IDs must be unique")
            unique[point.point_id] = point
        selected = tuple(unique.values())[:self.config.max_points]
        if not selected:
            self.reset()
            self._timestamp_s = timestamp
            return SparseTrackReport("LOST", (), 0, 0, timestamp, None,
                                     "CURRENT_MEASUREMENT_EMPTY", True)
        height, width = gray.shape
        if any(not (0.0 <= point.xy[0] < width and 0.0 <= point.xy[1] < height)
               for point in selected):
            raise ValueError("measurement point outside frame")
        self._gray = gray
        self._points = selected
        self._timestamp_s = timestamp
        self._last_measurement_timestamp_s = timestamp
        output = tuple(SparseTrackedPoint(
            point.point_id, point.xy, point.role, 0.0, float("nan"), None
        ) for point in selected)
        return SparseTrackReport("MEASURED", output, len(selected), len(selected),
                                 timestamp, 0.0, "CURRENT_MEASUREMENT_ACCEPTED", True)

    def track(
            self, frame: np.ndarray, timestamp_s: float,
            *, expected_xy_by_id: Mapping[str, Sequence[float]] | None = None,
            measurement_timestamp_s: float | None = None) -> SparseTrackReport:
        """Perform one causal previous-to-current LK update.

        ``expected_xy_by_id`` is an optional prediction from the current pose
        model.  It is only a consistency filter; it is never used to create a
        point when LK did not observe one.
        """
        gray = _gray_uint8(frame)
        self.last_flow_audit = {"requested": self.config.flow_region,
                                "executed": "none", "fallback_reason": None}
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp_s must be finite")
        if self._timestamp_s is not None and timestamp <= self._timestamp_s:
            raise ValueError("timestamps must increase causally")
        if self._gray is None or self._timestamp_s is None or not self._points:
            self._timestamp_s = timestamp
            return SparseTrackReport("LOST", (), 0, 0, timestamp, None,
                                     "NO_CAUSAL_PRIOR", False)
        if timestamp <= self._timestamp_s:
            raise ValueError("timestamps must increase causally")
        if measurement_timestamp_s is not None:
            measurement_timestamp = float(measurement_timestamp_s)
            if not math.isfinite(measurement_timestamp) or measurement_timestamp > timestamp:
                raise ValueError("measurement_timestamp_s must be finite and no later than the frame")
        if expected_xy_by_id is not None:
            for point_id, expected in expected_xy_by_id.items():
                if len(expected) != 2 or not all(math.isfinite(float(v)) for v in expected):
                    raise ValueError(f"invalid expected position for {point_id}")

        previous_points = np.asarray([point.xy for point in self._points], dtype=np.float32).reshape(-1, 1, 2)
        if self._gray.shape != gray.shape:
            raise ValueError("frame dimensions changed; a fresh measurement is required")
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                    self.config.max_iterations, self.config.epsilon)
        height, width = gray.shape

        def flow_in_region(rect):
            x0, y0, x1, y1 = rect
            offset = np.asarray([x0, y0], np.float32)
            # Contiguous crops prevent OpenCV from using a parent image's
            # border pixels implicitly. Both images have exactly the same ROI.
            before = np.ascontiguousarray(self._gray[y0:y1, x0:x1])
            after = np.ascontiguousarray(gray[y0:y1, x0:x1])
            forward, sf, _ = cv2.calcOpticalFlowPyrLK(
                before, after, previous_points-offset, None,
                winSize=self.config.window_size, maxLevel=self.config.max_level,
                criteria=criteria)
            backward, sb, _ = cv2.calcOpticalFlowPyrLK(
                after, before, forward, None,
                winSize=self.config.window_size, maxLevel=self.config.max_level,
                criteria=criteria) if forward is not None else (None, None, None)
            return (forward+offset if forward is not None else None, sf,
                    backward+offset if backward is not None else None, sb)

        full = (0, 0, width, height)
        region = full
        if self.config.flow_region == "local":
            pad = self.config.roi_padding_px
            # Align to the pyramid grid: retain the full-frame sampling phase.
            alignment = 1 << self.config.max_level
            low = np.floor((previous_points.min(axis=(0, 1))-pad)/alignment)*alignment
            high = np.ceil((previous_points.max(axis=(0, 1))+pad+1)/alignment)*alignment
            region = (max(0, int(low[0])), max(0, int(low[1])),
                      min(width, int(high[0])), min(height, int(high[1])))
            if (region[2]-region[0])*(region[3]-region[1]) >= .8*width*height:
                region = full
                self.last_flow_audit['fallback_reason'] = 'ROI_NOT_SMALLER'
        self.last_flow_audit.update(roi_xyxy=region,
            area_fraction=(region[2]-region[0])*(region[3]-region[1])/(width*height),
            executed='full' if region == full else 'local')
        current_points, status_forward, backward_points, status_backward = flow_in_region(region)
        if region != full:
            fallback = None
            if current_points is None or backward_points is None:
                fallback = 'LOCAL_LK_INVALID'
            else:
                valid = ((status_forward[:, 0] != 0) & (status_backward[:, 0] != 0) &
                         np.isfinite(current_points[:, 0]).all(axis=1) &
                         np.isfinite(backward_points[:, 0]).all(axis=1))
                self.last_flow_audit['invalid_local_points'] = int((~valid).sum())
                # One untextured detector point is not evidence of a crop
                # boundary failure. It is rejected by the ordinary point filter.
                if not valid.any():
                    fallback = 'NO_VALID_LOCAL_TRACK'
                # Do not retry because of a point the identical downstream
                # forward/backward filter will reject regardless of ROI.
                boundary_valid = valid & (np.linalg.norm(
                    backward_points[:, 0]-previous_points[:, 0], axis=1) <=
                    self.config.forward_backward_threshold_px)
                x0, y0, x1, y1 = region
                # Includes coarse-level LK support plus pyramid filter halo.
                guard = 64
                for points in (current_points, backward_points):
                    x, y = points[boundary_valid, 0, 0], points[boundary_valid, 0, 1]
                    if ((x0 > 0 and np.any(x < x0+guard)) or
                        (y0 > 0 and np.any(y < y0+guard)) or
                        (x1 < width and np.any(x >= x1-guard)) or
                        (y1 < height and np.any(y >= y1-guard))):
                        fallback = 'ARTIFICIAL_ROI_BOUNDARY'
            if fallback:
                current_points, status_forward, backward_points, status_backward = flow_in_region(full)
                self.last_flow_audit.update(executed='local_then_full', fallback_reason=fallback)
        kept: list[SparseTrackedPoint] = []
        for index, point in enumerate(self._points):
            if current_points is None or backward_points is None:
                break
            if not bool(status_forward[index, 0]) or not bool(status_backward[index, 0]):
                continue
            current_xy = np.asarray(current_points[index, 0], dtype=np.float64)
            backward_xy = np.asarray(backward_points[index, 0], dtype=np.float64)
            if not np.isfinite(current_xy).all() or not np.isfinite(backward_xy).all():
                continue
            if not (0.0 <= current_xy[0] < width and 0.0 <= current_xy[1] < height):
                continue
            fb_error = float(np.linalg.norm(backward_xy - previous_points[index, 0]))
            if fb_error > self.config.forward_backward_threshold_px:
                continue
            x = int(round(float(current_xy[0])))
            y = int(round(float(current_xy[1])))
            radius = int(self.config.texture_radius_px)
            if (x < radius or y < radius or
                    y + radius >= gray.shape[0] or x + radius >= gray.shape[1]):
                continue
            patch = gray[y - radius:y + radius + 1,
                         x - radius:x + radius + 1].astype(np.float32)
            # Both derivatives must use the same pixels. The cross term is
            # essential: a diagonal edge has two gradients but only one
            # observable displacement direction (the aperture problem).
            gx = (patch[1:-1, 2:] - patch[1:-1, :-2]) / 510.0
            gy = (patch[2:, 1:-1] - patch[:-2, 1:-1]) / 510.0
            xx, yy, xy = float(np.mean(gx*gx)), float(np.mean(gy*gy)), float(np.mean(gx*gy))
            texture = max(0.0, 0.5 * (xx + yy - math.hypot(xx - yy, 2.0 * xy)))
            if not math.isfinite(texture) or texture < self.config.minimum_texture_response:
                continue
            geometry_error = None
            if expected_xy_by_id is not None and point.point_id in expected_xy_by_id:
                expected = np.asarray(expected_xy_by_id[point.point_id], dtype=np.float64)
                geometry_error = float(np.linalg.norm(current_xy - expected))
                if geometry_error > self.config.geometry_residual_threshold_px:
                    continue
            kept.append(SparseTrackedPoint(
                point.point_id, (float(current_xy[0]), float(current_xy[1])), point.role,
                fb_error, texture, geometry_error))

        age_ms = None
        if self._last_measurement_timestamp_s is not None:
            age_ms = max(0.0, (timestamp - self._last_measurement_timestamp_s) * 1000.0)
        attempted_count = len(self._points)
        if len(kept) < self.config.minimum_points:
            self._gray = gray
            self._timestamp_s = timestamp
            self._points = ()
            return SparseTrackReport(
                "LOST", tuple(kept), attempted_count, len(kept), timestamp,
                age_ms, "INSUFFICIENT_CAUSAL_TRACKS", False)

        self._gray = gray
        self._timestamp_s = timestamp
        self._points = tuple(SparseTrackPoint(
            item.point_id, item.xy, item.role, True
        ) for item in kept)
        if age_ms is not None and age_ms > self.config.max_prediction_age_ms:
            self._points = ()
            return SparseTrackReport(
                "REFRESH_REQUIRED", tuple(kept), attempted_count, len(kept), timestamp,
                age_ms, "DETECTOR_REFRESH_DUE", False)
        return SparseTrackReport(
            "TRACKED", tuple(kept), attempted_count, len(kept), timestamp,
            age_ms, "CAUSAL_LK_ACCEPTED", False)
