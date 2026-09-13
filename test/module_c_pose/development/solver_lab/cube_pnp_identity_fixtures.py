"""全部跨层无序四角集合与离轴中心身份的确定性案例枚举。"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from core.shared import CENTERS_3D
from cube_pnp_prototype import CubePointRef
from cube_pnp_staged_fixtures import StagedFixture
from test_cube_pnp_completeness import random_rvec


IDENTITY_PROTOCOL = "staged-identities-v1"
IDENTITY_SEED = 20260911
OFF_AXIS_CENTERS = (2, 3, 4, 5)


def enumerate_cross_layer_corner_sets() -> list[tuple[int, ...]]:
    """返回36个2+2、16个1+3和16个3+1无序模型角点集合。"""
    top = range(4)
    bottom = range(4, 8)
    layouts = []
    for top_count in (2, 1, 3):
        bottom_count = 4 - top_count
        layouts.extend(
            tuple(top_indices + bottom_indices)
            for top_indices in itertools.combinations(top, top_count)
            for bottom_indices in itertools.combinations(bottom, bottom_count)
        )
    if len(layouts) != 68 or len(set(layouts)) != 68:
        raise RuntimeError("cross-layer corner enumeration must contain 68 sets")
    return layouts


def _layout_label(indices: tuple[int, ...]) -> str:
    top = "".join(str(i) for i in indices if i < 4)
    bottom = "".join(str(i) for i in indices if i >= 4)
    return f"{len(top)}p{len(bottom)}_t{top}_b{bottom}"


def generate_identity_fixtures() -> list[StagedFixture]:
    """每个角点集合×离轴中心生成一个中心朝向相机的一般位置姿态。"""
    fixtures = []
    for layout_index, corner_indices in enumerate(enumerate_cross_layer_corner_sets()):
        for center_index in OFF_AXIS_CENTERS:
            combination_index = layout_index * len(OFF_AXIS_CENTERS) + center_index - 2
            rng = np.random.default_rng(IDENTITY_SEED + combination_index)
            center_normal = CENTERS_3D[center_index] / np.linalg.norm(CENTERS_3D[center_index])
            for _ in range(1000):
                rvec = random_rvec(rng)
                rotation, _ = cv2.Rodrigues(rvec)
                if float((rotation @ center_normal)[2]) < -0.20:
                    break
            else:
                raise RuntimeError("failed to sample a visible-center pose")
            theta1, theta2 = rng.uniform(-40.0, 40.0, size=2)
            tvec = np.array([
                [rng.uniform(-0.7, 0.7)],
                [rng.uniform(-0.5, 0.5)],
                [rng.uniform(11.0, 17.0)],
            ])
            label = f"{_layout_label(corner_indices)}_c{center_index}"
            fixtures.append(StagedFixture(
                label=label,
                category=f"{len([i for i in corner_indices if i < 4])}+"
                         f"{len([i for i in corner_indices if i >= 4])}",
                corner_refs=tuple(CubePointRef("corner", i) for i in corner_indices),
                center_ref=CubePointRef("center", center_index),
                rvec=rvec,
                tvec=tvec,
                theta1_deg=float(theta1),
                theta2_deg=float(theta2),
            ))
    if len(fixtures) != 272:
        raise RuntimeError("identity matrix must contain 272 fixtures")
    return fixtures
