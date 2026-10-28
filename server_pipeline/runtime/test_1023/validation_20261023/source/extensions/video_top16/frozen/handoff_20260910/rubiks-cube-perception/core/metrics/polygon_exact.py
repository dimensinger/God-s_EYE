"""Bounded exact IoU arithmetic for already-produced 2D convex polygons.

Every finite float64 coordinate is converted with ``Fraction.from_float``.
Consequently an ``OK`` result is exact for those binary floating-point input
coordinates.  It does not certify the upstream projection, visibility, depth
clipping, identity assignment, or the 80-degree evaluation set.  The public
result therefore always reports ``source_geometry_certified=False``.

Regions are unions of convex pieces.  Input pieces may overlap: incremental
exact half-plane subtraction partitions them into interior-disjoint convex
pieces before area is accumulated.  No positive-area fragment is discarded.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from itertools import islice
import math
from numbers import Integral
import time
from typing import Sequence

import numpy as np


Point = tuple[Fraction, Fraction]
Polygon = tuple[Point, ...]
STRICT_IOU_THRESHOLD = Fraction(3, 4)


class ExactPolygonStatus(str, Enum):
    OK = "OK"
    INVALID_INPUT = "INVALID_INPUT"
    NON_CONVEX_INPUT = "NON_CONVEX_INPUT"
    ZERO_UNION_INDETERMINATE = "ZERO_UNION_INDETERMINATE"
    WORK_LIMIT_EXCEEDED = "WORK_LIMIT_EXCEEDED"
    TIME_LIMIT_EXCEEDED = "TIME_LIMIT_EXCEEDED"
    ARITHMETIC_INDETERMINATE = "ARITHMETIC_INDETERMINATE"


class ExactThresholdRelation(str, Enum):
    ABOVE = "ABOVE_STRICT_THRESHOLD"
    EQUAL = "EQUAL_TO_THRESHOLD"
    BELOW = "BELOW_THRESHOLD"
    INDETERMINATE = "INDETERMINATE"


@dataclass(frozen=True)
class ExactPolygonConfig:
    """Hard resource bounds for an offline exact calculation."""

    max_input_polygons_per_region: int = 64
    max_vertices_per_input_polygon: int = 64
    max_generated_vertices_per_piece: int = 256
    max_generated_pieces: int = 4096
    max_work_units: int = 250_000
    max_fraction_bits: int = 4096
    timeout_ms: float = 1000.0

    def __post_init__(self):
        for name in (
            "max_input_polygons_per_region",
            "max_vertices_per_input_polygon",
            "max_generated_vertices_per_piece",
            "max_generated_pieces",
            "max_work_units",
            "max_fraction_bits",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(float(self.timeout_ms)) or self.timeout_ms <= 0.0:
            raise ValueError("timeout_ms must be positive and finite")


@dataclass(frozen=True)
class ExactPolygonIoUResult:
    status: ExactPolygonStatus
    relation: ExactThresholdRelation
    intersection_area: Fraction | None
    union_area: Fraction | None
    iou: Fraction | None
    threshold: Fraction
    passes_strict_threshold: bool | None
    source_geometry_certified: bool
    exact_for_input_float64_coordinates: bool
    work_units: int
    generated_piece_peak: int
    elapsed_ms: float
    message: str

    @property
    def iou_float(self) -> float | None:
        """Display-only approximation; threshold decisions never use it."""

        return None if self.iou is None else float(self.iou)


class _BoundExceeded(RuntimeError):
    def __init__(self, status: ExactPolygonStatus, message: str):
        super().__init__(message)
        self.status = status


class _PolygonInputError(ValueError):
    def __init__(self, status: ExactPolygonStatus, message: str):
        super().__init__(message)
        self.status = status


class _WorkBudget:
    def __init__(self, config: ExactPolygonConfig):
        self.config = config
        self.started_s = time.perf_counter()
        self.work_units = 0
        self.generated_piece_peak = 0

    @property
    def elapsed_ms(self) -> float:
        return max(0.0, (time.perf_counter() - self.started_s) * 1000.0)

    def charge(self, units: int = 1):
        self.work_units += int(units)
        if self.work_units > self.config.max_work_units:
            raise _BoundExceeded(
                ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
                f"exact polygon work exceeded {self.config.max_work_units} units",
            )
        if self.elapsed_ms >= self.config.timeout_ms:
            raise _BoundExceeded(
                ExactPolygonStatus.TIME_LIMIT_EXCEEDED,
                f"exact polygon time exceeded {self.config.timeout_ms:g} ms",
            )

    def check_fraction(self, value: Fraction):
        self.charge()
        bits = max(abs(value.numerator).bit_length(), value.denominator.bit_length())
        if bits > self.config.max_fraction_bits:
            raise _BoundExceeded(
                ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
                f"exact fraction exceeded {self.config.max_fraction_bits} bits",
            )

    def register_pieces(self, count: int):
        self.generated_piece_peak = max(self.generated_piece_peak, int(count))
        if count > self.config.max_generated_pieces:
            raise _BoundExceeded(
                ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
                f"exact partition exceeded {self.config.max_generated_pieces} pieces",
            )
        self.charge()


def _cross(first: Point, second: Point, third: Point) -> Fraction:
    return ((second[0] - first[0]) * (third[1] - first[1])
            - (second[1] - first[1]) * (third[0] - first[0]))


def _twice_signed_area(polygon: Polygon) -> Fraction:
    return sum(
        (point[0] * polygon[(index + 1) % len(polygon)][1]
         - point[1] * polygon[(index + 1) % len(polygon)][0])
        for index, point in enumerate(polygon)
    )


def _area(polygon: Polygon, budget: _WorkBudget | None = None) -> Fraction:
    if len(polygon) < 3:
        return Fraction(0)
    result = abs(_twice_signed_area(polygon)) / 2
    if budget is not None:
        budget.check_fraction(result)
    return result


def _between(first: Point, middle: Point, last: Point) -> bool:
    return (
        min(first[0], last[0]) <= middle[0] <= max(first[0], last[0])
        and min(first[1], last[1]) <= middle[1] <= max(first[1], last[1])
    )


def _on_segment(first: Point, point: Point, last: Point) -> bool:
    return _cross(first, point, last) == 0 and _between(first, point, last)


def _segments_intersect(first: Point, second: Point,
                        third: Point, fourth: Point) -> bool:
    abc = _cross(first, second, third)
    abd = _cross(first, second, fourth)
    cda = _cross(third, fourth, first)
    cdb = _cross(third, fourth, second)
    if ((abc > 0 > abd or abc < 0 < abd)
            and (cda > 0 > cdb or cda < 0 < cdb)):
        return True
    return (
        (abc == 0 and _on_segment(first, third, second))
        or (abd == 0 and _on_segment(first, fourth, second))
        or (cda == 0 and _on_segment(third, first, fourth))
        or (cdb == 0 and _on_segment(third, second, fourth))
    )


def _remove_collinear_vertices(points: Sequence[Point]) -> Polygon:
    result = list(points)
    changed = True
    while changed and len(result) >= 3:
        changed = False
        for index in range(len(result)):
            previous = result[index - 1]
            current = result[index]
            following = result[(index + 1) % len(result)]
            if _cross(previous, current, following) == 0:
                if not _between(previous, current, following):
                    raise _PolygonInputError(
                        ExactPolygonStatus.INVALID_INPUT,
                        "polygon contains a collinear backtracking edge",
                    )
                del result[index]
                changed = True
                break
    return tuple(result)


def _clean_generated(points: Sequence[Point], budget: _WorkBudget) -> Polygon:
    if not points:
        return ()
    deduplicated = []
    for point in points:
        if not deduplicated or point != deduplicated[-1]:
            deduplicated.append(point)
    if len(deduplicated) > 1 and deduplicated[0] == deduplicated[-1]:
        deduplicated.pop()
    if len(deduplicated) < 3:
        return ()
    try:
        result = _remove_collinear_vertices(deduplicated)
    except _PolygonInputError as error:
        raise _BoundExceeded(
            ExactPolygonStatus.ARITHMETIC_INDETERMINATE,
            f"generated clipping polygon became invalid: {error}",
        ) from error
    if len(result) < 3 or _twice_signed_area(result) == 0:
        return ()
    if _twice_signed_area(result) < 0:
        result = tuple(reversed(result))
    if len(result) > budget.config.max_generated_vertices_per_piece:
        raise _BoundExceeded(
            ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
            "generated polygon vertex limit exceeded",
        )
    budget.charge(len(result))
    return result


def _coerce_region(region, name: str, budget: _WorkBudget,
                   *, none_is_empty: bool) -> tuple[object, ...]:
    if region is None:
        if none_is_empty:
            return ()
        raise _PolygonInputError(
            ExactPolygonStatus.INVALID_INPUT, f"{name} region may not be None"
        )
    budget.charge(0)
    if isinstance(region, np.ndarray):
        if region.ndim == 2 and region.shape[1:] == (2,):
            if len(region) > budget.config.max_vertices_per_input_polygon + 1:
                raise _BoundExceeded(
                    ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
                    f"{name} polygon exceeds the input vertex limit",
                )
            raw = (region,)
        elif region.ndim == 3 and region.shape[2:] == (2,):
            if len(region) > budget.config.max_input_polygons_per_region:
                raise _BoundExceeded(
                    ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
                    f"{name} region exceeds the input polygon limit",
                )
            raw = tuple(region[index] for index in range(len(region)))
        else:
            raise _PolygonInputError(
                ExactPolygonStatus.INVALID_INPUT,
                f"{name} region array must have shape (N,2) or (P,N,2)",
            )
    else:
        outer_limit = max(
            budget.config.max_input_polygons_per_region,
            budget.config.max_vertices_per_input_polygon + 1,
        )
        try:
            iterator = iter(region)
            outer = tuple(islice(iterator, outer_limit + 1))
        except TypeError as error:
            raise _PolygonInputError(
                ExactPolygonStatus.INVALID_INPUT,
                f"{name} region must be an iterable of convex polygons",
            ) from error
        budget.charge(len(outer))
        if len(outer) > outer_limit:
            raise _BoundExceeded(
                ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
                f"{name} input exceeds a bounded outer sequence limit",
            )
        if not outer:
            return ()
        first = outer[0]
        if isinstance(first, np.ndarray):
            first_is_point = first.shape == (2,)
        elif isinstance(first, (list, tuple)):
            first_is_point = (
                len(first) == 2 and all(np.isscalar(value) for value in first)
            )
        else:
            first_is_point = False
        if first_is_point:
            if len(outer) > budget.config.max_vertices_per_input_polygon + 1:
                raise _BoundExceeded(
                    ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
                    f"{name} polygon exceeds the input vertex limit",
                )
            raw = (outer,)
        else:
            raw = outer
    if len(raw) > budget.config.max_input_polygons_per_region:
        raise _BoundExceeded(
            ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
            f"{name} region exceeds the input polygon limit",
        )
    return raw


def _normalize_polygon(value, name: str, index: int,
                       budget: _WorkBudget) -> Polygon:
    if isinstance(value, np.ndarray):
        if len(value) > budget.config.max_vertices_per_input_polygon + 1:
            raise _BoundExceeded(
                ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
                f"{name} polygon {index} exceeds the input vertex limit",
            )
        raw_value = value
    else:
        try:
            raw_value = tuple(islice(
                iter(value), budget.config.max_vertices_per_input_polygon + 2
            ))
        except TypeError as error:
            raise _PolygonInputError(
                ExactPolygonStatus.INVALID_INPUT,
                f"{name} polygon {index} is not an iterable of points",
            ) from error
        budget.charge(len(raw_value))
        if len(raw_value) > budget.config.max_vertices_per_input_polygon + 1:
            raise _BoundExceeded(
                ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
                f"{name} polygon {index} exceeds the input vertex limit",
            )
    try:
        array = np.asarray(raw_value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise _PolygonInputError(
            ExactPolygonStatus.INVALID_INPUT,
            f"{name} polygon {index} is not numeric",
        ) from error
    if array.ndim != 2 or array.shape[1:] != (2,) or len(array) < 3:
        raise _PolygonInputError(
            ExactPolygonStatus.INVALID_INPUT,
            f"{name} polygon {index} must have shape (N,2), N>=3",
        )
    if len(array) > budget.config.max_vertices_per_input_polygon + 1:
        raise _BoundExceeded(
            ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
            f"{name} polygon {index} exceeds the input vertex limit",
        )
    if not bool(np.all(np.isfinite(array))):
        raise _PolygonInputError(
            ExactPolygonStatus.INVALID_INPUT,
            f"{name} polygon {index} contains a non-finite coordinate",
        )
    points = []
    for row in array:
        point = (Fraction.from_float(float(row[0])),
                 Fraction.from_float(float(row[1])))
        budget.check_fraction(point[0])
        budget.check_fraction(point[1])
        points.append(point)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    if len(points) > budget.config.max_vertices_per_input_polygon:
        raise _BoundExceeded(
            ExactPolygonStatus.WORK_LIMIT_EXCEEDED,
            f"{name} polygon {index} exceeds the input vertex limit",
        )
    if len(points) < 3 or len(set(points)) != len(points):
        raise _PolygonInputError(
            ExactPolygonStatus.INVALID_INPUT,
            f"{name} polygon {index} has too few distinct vertices or repeats a vertex",
        )
    count = len(points)
    for first_edge in range(count):
        first_next = (first_edge + 1) % count
        for second_edge in range(first_edge + 1, count):
            second_next = (second_edge + 1) % count
            if (first_edge == second_edge or first_next == second_edge
                    or second_next == first_edge):
                continue
            budget.charge()
            if _segments_intersect(
                points[first_edge], points[first_next],
                points[second_edge], points[second_next],
            ):
                raise _PolygonInputError(
                    ExactPolygonStatus.INVALID_INPUT,
                    f"{name} polygon {index} self-intersects",
                )
    normalized = _remove_collinear_vertices(points)
    if len(normalized) < 3 or _twice_signed_area(normalized) == 0:
        raise _PolygonInputError(
            ExactPolygonStatus.INVALID_INPUT,
            f"{name} polygon {index} has zero exact area",
        )
    if _twice_signed_area(normalized) < 0:
        normalized = tuple(reversed(normalized))
    if any(
        _cross(normalized[position - 1], normalized[position],
               normalized[(position + 1) % len(normalized)]) <= 0
        for position in range(len(normalized))
    ):
        raise _PolygonInputError(
            ExactPolygonStatus.NON_CONVEX_INPUT,
            f"{name} polygon {index} is not convex",
        )
    budget.charge(len(normalized))
    return normalized


def _normalize_region(region, name: str, budget: _WorkBudget,
                      *, none_is_empty: bool) -> tuple[Polygon, ...]:
    raw = _coerce_region(region, name, budget, none_is_empty=none_is_empty)
    return tuple(
        _normalize_polygon(polygon, name, index, budget)
        for index, polygon in enumerate(raw)
    )


def _halfplane_value(edge_start: Point, edge_end: Point, point: Point) -> Fraction:
    return _cross(edge_start, edge_end, point)


def _segment_line_intersection(previous: Point, current: Point,
                               previous_value: Fraction,
                               current_value: Fraction,
                               budget: _WorkBudget) -> Point:
    denominator = previous_value - current_value
    if denominator == 0:
        raise _BoundExceeded(
            ExactPolygonStatus.ARITHMETIC_INDETERMINATE,
            "clipping transition had a zero exact denominator",
        )
    fraction = previous_value / denominator
    result = (
        previous[0] + fraction * (current[0] - previous[0]),
        previous[1] + fraction * (current[1] - previous[1]),
    )
    budget.check_fraction(result[0])
    budget.check_fraction(result[1])
    return result


def _clip_halfplane(subject: Polygon, edge_start: Point, edge_end: Point,
                    keep_inside: bool, budget: _WorkBudget) -> Polygon:
    if not subject:
        return ()

    def accepted(value: Fraction) -> bool:
        return value >= 0 if keep_inside else value <= 0

    result = []
    previous = subject[-1]
    previous_value = _halfplane_value(edge_start, edge_end, previous)
    previous_accepted = accepted(previous_value)
    for current in subject:
        budget.charge()
        current_value = _halfplane_value(edge_start, edge_end, current)
        current_accepted = accepted(current_value)
        if current_accepted != previous_accepted:
            result.append(_segment_line_intersection(
                previous, current, previous_value, current_value, budget
            ))
        if current_accepted:
            result.append(current)
        previous = current
        previous_value = current_value
        previous_accepted = current_accepted
    return _clean_generated(result, budget)


def _subtract_convex(subject: Polygon, clip: Polygon,
                     budget: _WorkBudget) -> tuple[Polygon, ...]:
    """Return an interior-disjoint convex partition of ``subject \\ clip``."""

    inside_remainder = subject
    outside_pieces = []
    for index, start in enumerate(clip):
        if not inside_remainder:
            break
        end = clip[(index + 1) % len(clip)]
        outside = _clip_halfplane(
            inside_remainder, start, end, False, budget
        )
        if outside and _area(outside, budget) > 0:
            outside_pieces.append(outside)
        inside_remainder = _clip_halfplane(
            inside_remainder, start, end, True, budget
        )
        budget.register_pieces(len(outside_pieces) + int(bool(inside_remainder)))
    return tuple(outside_pieces)


def _disjoint_union(polygons: Sequence[Polygon],
                    budget: _WorkBudget) -> tuple[Polygon, ...]:
    disjoint: list[Polygon] = []
    for polygon in polygons:
        remaining = [polygon]
        for covered in disjoint:
            next_remaining = []
            for fragment in remaining:
                next_remaining.extend(_subtract_convex(fragment, covered, budget))
            remaining = next_remaining
            budget.register_pieces(len(disjoint) + len(remaining))
            if not remaining:
                break
        disjoint.extend(remaining)
        budget.register_pieces(len(disjoint))
    return tuple(disjoint)


def _indeterminate_result(status: ExactPolygonStatus, budget: _WorkBudget,
                          message: str) -> ExactPolygonIoUResult:
    return ExactPolygonIoUResult(
        status=status,
        relation=ExactThresholdRelation.INDETERMINATE,
        intersection_area=None,
        union_area=None,
        iou=None,
        threshold=STRICT_IOU_THRESHOLD,
        passes_strict_threshold=None,
        source_geometry_certified=False,
        exact_for_input_float64_coordinates=False,
        work_units=budget.work_units,
        generated_piece_peak=budget.generated_piece_peak,
        elapsed_ms=budget.elapsed_ms,
        message=message,
    )


def exact_convex_region_iou(
    ground_truth_convex_pieces,
    predicted_convex_pieces=None,
    *,
    config: ExactPolygonConfig = ExactPolygonConfig(),
) -> ExactPolygonIoUResult:
    """Compute exact region IoU and compare it strictly with ``3/4``.

    ``predicted_convex_pieces=None`` is an empty predicted region.  Invalid or
    non-convex pieces and every resource-limit exit are indeterminate.  They can
    never be converted to a passing threshold decision.
    """

    if not isinstance(config, ExactPolygonConfig):
        raise TypeError("config must be ExactPolygonConfig")
    budget = _WorkBudget(config)
    try:
        truth = _normalize_region(
            ground_truth_convex_pieces, "ground-truth", budget,
            none_is_empty=False,
        )
        predicted = _normalize_region(
            predicted_convex_pieces, "predicted", budget,
            none_is_empty=True,
        )
        truth_union = _disjoint_union(truth, budget)
        predicted_union = _disjoint_union(predicted, budget)
        combined_union = _disjoint_union(
            truth_union + predicted_union, budget
        )
        truth_area = sum(
            (_area(piece, budget) for piece in truth_union), Fraction(0)
        )
        predicted_area = sum(
            (_area(piece, budget) for piece in predicted_union), Fraction(0)
        )
        union_area = sum(
            (_area(piece, budget) for piece in combined_union), Fraction(0)
        )
        budget.check_fraction(truth_area)
        budget.check_fraction(predicted_area)
        budget.check_fraction(union_area)
        intersection_area = truth_area + predicted_area - union_area
        budget.check_fraction(intersection_area)
        if (intersection_area < 0
                or intersection_area > min(truth_area, predicted_area)):
            return _indeterminate_result(
                ExactPolygonStatus.ARITHMETIC_INDETERMINATE, budget,
                "exact union partition violated an area invariant",
            )
        if union_area == 0:
            return _indeterminate_result(
                ExactPolygonStatus.ZERO_UNION_INDETERMINATE, budget,
                "both exact input regions have zero union area",
            )
        iou = intersection_area / union_area
        budget.check_fraction(iou)
        if iou > STRICT_IOU_THRESHOLD:
            relation = ExactThresholdRelation.ABOVE
            passes = True
        elif iou == STRICT_IOU_THRESHOLD:
            relation = ExactThresholdRelation.EQUAL
            passes = False
        else:
            relation = ExactThresholdRelation.BELOW
            passes = False
        return ExactPolygonIoUResult(
            status=ExactPolygonStatus.OK,
            relation=relation,
            intersection_area=intersection_area,
            union_area=union_area,
            iou=iou,
            threshold=STRICT_IOU_THRESHOLD,
            passes_strict_threshold=passes,
            source_geometry_certified=False,
            exact_for_input_float64_coordinates=True,
            work_units=budget.work_units,
            generated_piece_peak=budget.generated_piece_peak,
            elapsed_ms=budget.elapsed_ms,
            message=(
                "exact for the supplied float64 2D coordinates only; upstream "
                "projection, clipping, visibility and evaluation-set geometry "
                "remain uncertified"
            ),
        )
    except _PolygonInputError as error:
        return _indeterminate_result(error.status, budget, str(error))
    except _BoundExceeded as error:
        return _indeterminate_result(error.status, budget, str(error))


__all__ = [
    "ExactPolygonConfig",
    "ExactPolygonIoUResult",
    "ExactPolygonStatus",
    "ExactThresholdRelation",
    "STRICT_IOU_THRESHOLD",
    "exact_convex_region_iou",
]
