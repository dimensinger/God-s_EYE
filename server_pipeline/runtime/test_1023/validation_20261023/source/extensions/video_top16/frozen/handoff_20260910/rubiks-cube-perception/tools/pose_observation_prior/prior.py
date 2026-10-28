"""Runtime lookup and anonymous assignment score for frozen observation priors."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def confidence_bin(value: float) -> int:
    if value < 0.5:
        return 0
    if value < 0.75:
        return 1
    return 2


def position_bin(xy: list[float] | np.ndarray) -> tuple[int, int]:
    xy = np.asarray(xy, float)
    return tuple(np.minimum(3, np.maximum(0, np.floor(xy * 4).astype(int))))


class ObservationPrior:
    def __init__(self, payload: dict):
        self.payload = payload

    @classmethod
    def load(cls, path: str | Path) -> "ObservationPrior":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def covariance_roi320(self, point: dict, model: str = "conditional") -> np.ndarray:
        kind = point["kind"]
        if model == "class_only":
            key = kind
        elif model == "class_confidence":
            key = f"{kind}/c{confidence_bin(point['confidence'])}"
        else:
            bx, by = position_bin(point["xy_roi_norm"])
            key = f"{kind}/c{confidence_bin(point['confidence'])}/x{bx}y{by}"
        row = self.payload["covariance"][model].get(key)
        if row is None:
            return self.covariance_roi320(point, "class_only")
        return np.asarray(row["covariance"], float)

    def covariance_full(self, point: dict, model: str = "conditional") -> np.ndarray:
        if model == "class_only_full_image":
            return np.asarray(
                self.payload["covariance"]["class_only_full_image"][point["kind"]]["covariance"],
                float,
            )
        scale = np.diag([float(point["crop_side_x"]) / 320.0,
                         float(point["crop_side_y"]) / 320.0])
        covariance = scale @ self.covariance_roi320(point, model) @ scale
        return (covariance + covariance.T) / 2

    def reliability(self, point: dict, model: str = "conditional") -> float:
        kind = point["kind"]
        if model == "class_only":
            key = kind
        elif model == "class_confidence":
            key = f"{kind}/c{confidence_bin(point['confidence'])}"
        else:
            bx, by = position_bin(point["xy_roi_norm"])
            key = f"{kind}/c{confidence_bin(point['confidence'])}/x{bx}y{by}"
        row = self.payload["reliability"][model].get(key)
        if row is None:
            return self.reliability(point, "class_only")
        return float(row["r"])


def huber(norm: float, delta: float) -> float:
    return 0.5 * norm * norm if norm <= delta else delta * (norm - 0.5 * delta)


def assignment_score(observed: list[dict], projected_by_kind: dict[str, np.ndarray],
                     prior: ObservationPrior, covariance_model: str, reliability_model: str,
                     lambda_reliability: float, kappa: float, huber_delta: float) -> dict:
    """Score one pose using real-point/dummy competition in one assignment."""
    total = 0.0
    real_matches = 0
    dummy_matches = 0
    by_kind = {}
    for kind in ("center", "vertex"):
        points = [point for point in observed if point["kind"] == kind]
        model = np.asarray(projected_by_kind.get(kind, []), float).reshape(-1, 2)
        n, m = len(points), len(model)
        if not n:
            by_kind[kind] = {"real": 0, "dummy": 0, "cost": 0.0}
            continue
        matrix = np.full((n, m + n), 1e12, float)
        for i, point in enumerate(points):
            covariance = prior.covariance_full(point, covariance_model)
            inverse = np.linalg.inv(covariance)
            reliability = prior.reliability(point, reliability_model)
            for j in range(m):
                error = np.asarray(point["xy_full"], float) - model[j]
                mahal = math.sqrt(max(0.0, float(error @ inverse @ error)))
                matrix[i, j] = huber(mahal, huber_delta) - lambda_reliability * math.log(reliability)
            matrix[i, m + i] = kappa - lambda_reliability * math.log(1.0 - reliability)
        rows, cols = linear_sum_assignment(matrix)
        cost = float(matrix[rows, cols].sum())
        real = sum(int(col < m) for col in cols)
        dummy = n - real
        total += cost
        real_matches += real
        dummy_matches += dummy
        by_kind[kind] = {"real": real, "dummy": dummy, "cost": cost}
    return {"cost": total, "real_matches": real_matches, "dummy_matches": dummy_matches,
            "low_information": real_matches < 3, "by_kind": by_kind}
