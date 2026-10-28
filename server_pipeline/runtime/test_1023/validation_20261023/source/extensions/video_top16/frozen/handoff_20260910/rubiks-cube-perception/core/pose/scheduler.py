"""P5次数与软截止时间预算；所有昂贵调用在入口前预扣。"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import time
from typing import Callable


class BudgetMode(str, Enum):
    STRONG = "STRONG"
    WEAK = "WEAK"
    COLD = "COLD"


@dataclass(frozen=True)
class SchedulerConfig:
    strong_deadline_ms: float = 5.0
    weak_deadline_ms: float = 15.0
    cold_deadline_ms: float = 150.0
    strong_full_calls: int = 0
    weak_full_calls: int = 4
    cold_full_calls: int = 128
    max_full_refinements: int = 2

    def __post_init__(self):
        for name in ("strong_deadline_ms", "weak_deadline_ms", "cold_deadline_ms"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("strong_full_calls", "weak_full_calls", "cold_full_calls",
                     "max_full_refinements"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")


@dataclass
class FrameBudget:
    mode: BudgetMode
    start_s: float
    deadline_ms: float
    max_full_calls: int
    max_full_refinements: int
    clock: Callable[[], float] = time.perf_counter
    full_calls_used: int = 0
    full_refinements_used: int = 0
    overrun_count: int = 0
    stage_timings_ms: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        self.mode = BudgetMode(self.mode)
        if not math.isfinite(self.start_s) or not math.isfinite(self.deadline_ms):
            raise ValueError("budget times must be finite")
        if self.deadline_ms <= 0.0 or self.max_full_calls < 0 or self.max_full_refinements < 0:
            raise ValueError("deadline must be positive and call limits nonnegative")

    @classmethod
    def start(cls, mode: BudgetMode | str, config: SchedulerConfig = SchedulerConfig(),
              clock: Callable[[], float] = time.perf_counter) -> "FrameBudget":
        mode = BudgetMode(mode)
        if mode is BudgetMode.STRONG:
            deadline, calls = config.strong_deadline_ms, config.strong_full_calls
        elif mode is BudgetMode.WEAK:
            deadline, calls = config.weak_deadline_ms, config.weak_full_calls
        else:
            deadline, calls = config.cold_deadline_ms, config.cold_full_calls
        return cls(mode, clock(), deadline, calls, config.max_full_refinements, clock)

    @property
    def elapsed_ms(self) -> float:
        return max(0.0, (self.clock() - self.start_s) * 1000.0)

    @property
    def remaining_ms(self) -> float:
        return max(0.0, self.deadline_ms - self.elapsed_ms)

    @property
    def deadline_exceeded(self) -> bool:
        return self.elapsed_ms >= self.deadline_ms

    def reserve_full_call(self) -> bool:
        if self.deadline_exceeded or self.full_calls_used >= self.max_full_calls:
            return False
        self.full_calls_used += 1
        return True

    def reserve_full_refinement(self) -> bool:
        if (self.deadline_exceeded
                or self.full_refinements_used >= self.max_full_refinements):
            return False
        self.full_refinements_used += 1
        return True

    def promote_to_weak(self, config: SchedulerConfig = SchedulerConfig()) -> bool:
        """Allow weak recovery after a failed strong proposal on this frame.

        The weak deadline is measured from the original frame start. Work,
        refinement reservations, and timing records already consumed by the
        strong path remain charged. Repeated promotion cannot extend a weak
        frame, and this operation cannot turn a cold search into a fresh budget.
        """
        if self.mode is not BudgetMode.STRONG:
            return False
        if (config.weak_deadline_ms < self.deadline_ms
                or config.weak_full_calls < self.max_full_calls
                or config.max_full_refinements != self.max_full_refinements):
            raise ValueError("weak promotion must preserve the frame's refinement limit and existing allowances")
        if self.elapsed_ms >= config.weak_deadline_ms:
            return False
        self.mode = BudgetMode.WEAK
        self.deadline_ms = config.weak_deadline_ms
        self.max_full_calls = config.weak_full_calls
        return True

    def try_consume(self) -> bool:
        """与 ``refine_pose_known_association`` 的统一预算协议兼容。"""
        return self.reserve_full_refinement()

    def record_stage(self, name: str, started_s: float) -> float:
        elapsed = max(0.0, (self.clock() - started_s) * 1000.0)
        self.stage_timings_ms[name] = self.stage_timings_ms.get(name, 0.0) + elapsed
        if self.deadline_exceeded:
            self.overrun_count += 1
        return elapsed
