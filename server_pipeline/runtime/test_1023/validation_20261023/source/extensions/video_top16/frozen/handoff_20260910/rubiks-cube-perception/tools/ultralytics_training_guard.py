"""Keep bounded Ultralytics runs from rewriting an epoch-based schedule."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Mapping, Sequence


def sanitize_ultralytics_train_args(
    config: Mapping[str, Any],
    *,
    hours_limit_key: str = "time",
    drop_keys: Sequence[str] = (),
    maximum_hours: float = 12.0,
) -> tuple[dict[str, Any], float]:
    """Return args with Ultralytics ``time`` neutralized and a local limit.

    ``hours_limit_key`` may name a launcher-only field such as
    ``training_hours_limit``.  Regardless of its name, the returned mapping
    always contains ``time=None`` so BaseTrainer cannot recompute ``epochs`` and
    the cosine schedule from observed epoch duration.
    """
    if hours_limit_key not in config:
        raise ValueError(f"missing hours limit field: {hours_limit_key}")
    hours_limit = float(config[hours_limit_key])
    if not 0 < hours_limit <= maximum_hours:
        raise ValueError(f"hours limit must be in (0,{maximum_hours}]")
    result = dict(config)
    if hours_limit_key != "time":
        result.pop(hours_limit_key, None)
    for key in drop_keys:
        result.pop(key, None)
    result["time"] = None
    return result, hours_limit


@dataclass
class BoundedTrainingGuard:
    epochs_limit: int
    hours_limit: float
    clock: Callable[[], float] = time.monotonic
    started_monotonic: float | None = field(default=None, init=False)
    stop_reason: str | None = field(default=None, init=False)
    last_elapsed_seconds: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if not 1 <= int(self.epochs_limit) <= 120:
            raise ValueError("epochs_limit must be in 1..120")
        if not 0 < float(self.hours_limit) <= 12:
            raise ValueError("hours_limit must be in (0,12]")
        self.epochs_limit = int(self.epochs_limit)
        self.hours_limit = float(self.hours_limit)

    @property
    def seconds_limit(self) -> float:
        return self.hours_limit * 3600.0

    def _assert_epoch_contract(self, trainer: Any) -> None:
        actual = int(trainer.epochs)
        if actual != self.epochs_limit:
            raise AssertionError(
                f"Ultralytics changed trainer.epochs: {actual} != frozen {self.epochs_limit}"
            )

    def _elapsed(self) -> float:
        if self.started_monotonic is None:
            raise RuntimeError("bounded guard used before on_train_start")
        self.last_elapsed_seconds = max(0.0, float(self.clock()) - self.started_monotonic)
        return self.last_elapsed_seconds

    def _stop(self, trainer: Any, reason: str) -> None:
        trainer.stop = True
        if self.stop_reason is None:
            self.stop_reason = reason
        trainer.bounded_stop_reason = self.stop_reason
        trainer.bounded_elapsed_seconds = self.last_elapsed_seconds
        trainer.bounded_hours_limit = self.hours_limit
        trainer.bounded_epochs_limit = self.epochs_limit

    def on_train_start(self, trainer: Any) -> None:
        self._assert_epoch_contract(trainer)
        self.started_monotonic = float(self.clock())
        self.stop_reason = None
        self.last_elapsed_seconds = 0.0
        trainer.bounded_hours_limit = self.hours_limit
        trainer.bounded_epochs_limit = self.epochs_limit

    def on_train_batch_end(self, trainer: Any) -> None:
        self._assert_epoch_contract(trainer)
        if self._elapsed() >= self.seconds_limit:
            self._stop(trainer, "monotonic_hours_limit")

    def on_fit_epoch_end(self, trainer: Any) -> None:
        self._assert_epoch_contract(trainer)
        elapsed = self._elapsed()
        completed_epochs = int(trainer.epoch) + 1
        if completed_epochs >= self.epochs_limit:
            self._stop(trainer, "epoch_limit")
        elif elapsed >= self.seconds_limit:
            self._stop(trainer, "monotonic_hours_limit")

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs_limit": self.epochs_limit,
            "hours_limit": self.hours_limit,
            "ultralytics_time_argument": None,
            "clock": "time.monotonic",
            "started_monotonic": self.started_monotonic,
            "last_elapsed_seconds": self.last_elapsed_seconds,
            "stop_reason": self.stop_reason,
        }


def attach_bounded_training_guard(
    model: Any,
    *,
    epochs_limit: int,
    hours_limit: float,
    clock: Callable[[], float] = time.monotonic,
) -> BoundedTrainingGuard:
    guard = BoundedTrainingGuard(epochs_limit=epochs_limit, hours_limit=hours_limit, clock=clock)
    model.add_callback("on_train_start", guard.on_train_start)
    model.add_callback("on_train_batch_end", guard.on_train_batch_end)
    model.add_callback("on_fit_epoch_end", guard.on_fit_epoch_end)
    return guard
