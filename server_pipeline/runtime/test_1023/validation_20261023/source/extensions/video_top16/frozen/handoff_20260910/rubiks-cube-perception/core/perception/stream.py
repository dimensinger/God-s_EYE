"""Bounded latest-frame buffering and a causal, provisional ROI search policy."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from threading import Lock
import numpy as np


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    capture_timestamp_s: float
    image: np.ndarray


class LatestFrameQueue:
    def __init__(self, capacity=1):
        if capacity not in (1, 2, 3):
            raise ValueError("queue capacity must be 1, 2 or 3 frames")
        self.capacity, self.dropped = capacity, 0
        self._frames, self._lock = deque(), Lock()
        self._last_id, self._last_time = -1, -float("inf")

    def put(self, packet: FramePacket):
        with self._lock:
            if packet.frame_id <= self._last_id or not np.isfinite(packet.capture_timestamp_s) or packet.capture_timestamp_s < self._last_time:
                raise ValueError("source frame ids/time must advance causally")
            self._last_id, self._last_time = packet.frame_id, packet.capture_timestamp_s
            if len(self._frames) == self.capacity:
                self._frames.popleft()
                self.dropped += 1
            self._frames.append(packet)

    def take_latest(self):
        with self._lock:
            if not self._frames:
                return None
            result = self._frames.pop()
            self.dropped += len(self._frames)
            self._frames.clear()
            return result


class CausalRoiSelector:
    """Choose the *next* crop from fresh mask evidence, with periodic full search.

    This is an uncalibrated search policy, not a claim that pose/identity is
    tracked. It never fabricates a segmentation from a projected cube contour.
    """
    def __init__(self, search_interval=15, margin=0.35, probability_threshold=0.6):
        if search_interval < 1 or not 0 < margin <= 1 or not 0 < probability_threshold < 1:
            raise ValueError("invalid ROI search policy")
        self.search_interval, self.margin, self.threshold = search_interval, margin, probability_threshold
        self._last_id, self._last_search_id = -1, -search_interval
        self._pending_id, self._next = None, None
        self.reason = "COLD_FULL_IMAGE_SEARCH"

    def next_roi(self, frame_id):
        if self._pending_id is not None or frame_id <= self._last_id:
            raise ValueError("each causal frame needs exactly one selection and update")
        self._pending_id = frame_id
        if self._next is None or frame_id-self._last_search_id >= self.search_interval:
            self._last_search_id = frame_id
            self.reason = "FULL_IMAGE_SEARCH"
            return None
        self.reason = "PREVIOUS_FRESH_MASK_ROI"
        return self._next

    def update(self, result):
        import cv2
        frame_id = result["frame_id"]
        if frame_id != self._pending_id or result.get("source") != "fresh":
            raise ValueError("ROI update must come from the pending fresh frame")
        observation = result["mask"]
        if observation.frame_id != frame_id:
            raise ValueError("mask frame differs from current evidence")
        self._pending_id, self._last_id = None, frame_id
        previous, self._next = self._next, None
        if not observation.trained or any(result.get("overflow", {}).values()) or len(result["candidates"]) < 2:
            self.reason = "INSUFFICIENT_FRESH_EVIDENCE"
            return
        transform = observation.transform
        probability = observation.probability
        ih, iw = transform.input_hw
        # Remove padding in mask-head coordinates before components are formed.
        hh, ww = probability.shape
        yy, xx = np.mgrid[:hh, :ww]
        input_x, input_y = (xx+.5)*iw/ww-.5, (yy+.5)*ih/hh-.5
        px, py = transform.pad_xy
        rh, rw = transform.resized_hw
        valid = (input_x >= px-.5) & (input_x < px+rw-.5) & (input_y >= py-.5) & (input_y < py+rh-.5)
        foreground = ((probability >= self.threshold) & valid).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
        boxes = []
        for index in range(1, count):
            x, y, width, height, area = stats[index]
            if area < 9 or area > .92*valid.sum():
                continue
            # Pixel *edges* around the component; clipping occurs in ROI prepare.
            corners = np.array([[x*iw/ww-.5, y*ih/hh-.5], [(x+width)*iw/ww-.5, (y+height)*ih/hh-.5]])
            full = transform.map_points(corners, inverse=True)
            x0, y0 = full[0]
            x1, y1 = full[1]
            nearby = sum(x0-4 <= point["xy_full"][0] <= x1+4 and y0-4 <= point["xy_full"][1] <= y1+4 for point in result["candidates"])
            if nearby < 2:
                continue
            if previous is None:
                score = float(area)
            else:
                a, b, c, d = previous
                intersection = max(0, min(c, x1)-max(a, x0))*max(0, min(d, y1)-max(b, y0))
                score = intersection/max(1, (x1-x0)*(y1-y0))
            boxes.append((score, int(area), x0, y0, x1, y1))
        if not boxes:
            self.reason = "NO_RELIABLE_MASK_COMPONENT"
            return
        _, _, x0, y0, x1, y1 = max(boxes)
        mx, my = max(12, (x1-x0)*self.margin), max(12, (y1-y0)*self.margin)
        self._next = (x0-mx, y0-my, x1+mx, y1+my)
