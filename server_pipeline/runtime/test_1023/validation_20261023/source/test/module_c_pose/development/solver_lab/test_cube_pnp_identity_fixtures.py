"""272种角点集合×离轴中心身份矩阵的结构回归测试。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from core.shared import CENTERS_3D  # noqa: E402
from cube_pnp_identity_fixtures import (  # noqa: E402
    OFF_AXIS_CENTERS,
    enumerate_cross_layer_corner_sets,
    generate_identity_fixtures,
)


def main() -> None:
    layouts = enumerate_cross_layer_corner_sets()
    fixtures = generate_identity_fixtures()
    distribution = Counter(sum(index < 4 for index in layout) for layout in layouts)
    assert distribution == {2: 36, 1: 16, 3: 16}
    assert len(layouts) == len(set(layouts)) == 68
    assert len(fixtures) == 272
    assert Counter(item.center_ref.index for item in fixtures) == {
        center: 68 for center in OFF_AXIS_CENTERS
    }
    identities = {
        (tuple(ref.index for ref in item.corner_refs), item.center_ref.index)
        for item in fixtures
    }
    assert len(identities) == 272
    for fixture in fixtures:
        rotation, _ = cv2.Rodrigues(fixture.rvec)
        normal = CENTERS_3D[fixture.center_ref.index]
        normal = normal / np.linalg.norm(normal)
        assert float((rotation @ normal)[2]) < -0.20
    print("identity fixtures: 68 corner sets x 4 off-axis centers = 272")


if __name__ == "__main__":
    main()
