"""A–G 协议阶段 A：固定种子的二步法无噪声基准案例。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cube_pnp_prototype import CubePointRef
from test_cube_pnp_completeness import random_rvec


FIXTURE_PROTOCOL = "staged-a-v1"
FIXTURE_SEED = 20260910


@dataclass(frozen=True)
class StagedFixture:
    label: str
    category: str
    corner_refs: tuple[CubePointRef, ...]
    center_ref: CubePointRef
    rvec: np.ndarray
    tvec: np.ndarray
    theta1_deg: float
    theta2_deg: float


def generate_staged_fixtures(count: int, seed: int = FIXTURE_SEED) -> list[StagedFixture]:
    """生成可重复的 `2+2`/`1+3`、边界、小角与抵消案例。"""
    if count <= 0:
        raise ValueError("fixture count must be positive")
    rng = np.random.default_rng(seed)
    layouts = (
        (0, 2, 5, 7),  # 2+2
        (0, 4, 5, 7),  # 1+3
        (0, 1, 2, 7),  # 3+1
    )
    categories = ("general", "boundary", "small", "phi_zero", "large_phi")
    fixtures = []
    for index in range(count):
        category = categories[index % len(categories)]
        if category == "general":
            theta1, theta2 = rng.uniform(-35.0, 35.0, size=2)
        elif category == "boundary":
            sign = -1.0 if (index // len(categories)) % 2 else 1.0
            theta1 = sign * rng.uniform(42.0, 44.5)
            theta2 = rng.uniform(-30.0, 30.0)
        elif category == "small":
            theta1, theta2 = rng.uniform(-1.0, 1.0, size=2)
        elif category == "phi_zero":
            theta1 = float(rng.uniform(-40.0, 40.0))
            theta2 = -theta1
        else:
            sign = -1.0 if (index // len(categories)) % 2 else 1.0
            theta1 = sign * rng.uniform(38.0, 44.0)
            theta2 = sign * rng.uniform(38.0, 44.0)
        tvec = np.array([
            [rng.uniform(-1.2, 1.2)],
            [rng.uniform(-0.8, 0.8)],
            [rng.uniform(10.0, 19.0)],
        ])
        corner_indices = layouts[index % len(layouts)]
        fixtures.append(StagedFixture(
            label=f"{category}_{index:05d}",
            category=category,
            corner_refs=tuple(CubePointRef("corner", i) for i in corner_indices),
            center_ref=CubePointRef("center", 2 + index % 4),
            rvec=random_rvec(rng),
            tvec=tvec,
            theta1_deg=float(theta1),
            theta2_deg=float(theta2),
        ))
    return fixtures
