"""Frozen v0.5.7 R1 reference and the same-start adjustment interface."""
from __future__ import annotations

from pathlib import Path

from modules.v057.final_runner import Pipeline, OPTIONS
from modules.v057.composition import select_composed
from tools.pose_speedup_v05.baseline import canonical_reference_input


class Reference:
    def __init__(self, config_path: str | Path):
        self.pipeline = Pipeline(Path(config_path))

    @property
    def observations(self):
        return self.pipeline.observations

    def infer(self, observation: dict):
        """Complete online call; input is an observation and never GT."""
        return self.pipeline.infer(observation)

    def select(self, observation: dict):
        current = canonical_reference_input(observation)
        starts, selection = select_composed(
            current, self.pipeline.context, OPTIONS, index=self.pipeline.index)
        return current, starts, selection

    def adjust_same_starts(self, canonical_observation: dict, starts: list):
        """Use the exact R1 adjuster, settings and selected starts."""
        return self.pipeline.adjust(canonical_observation, starts,
                                    self.pipeline.pose_cfg,
                                    batch_settings=self.pipeline.batch_cfg)
