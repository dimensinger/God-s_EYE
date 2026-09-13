"""检查 f187 P3P 解的 _check_centers_visible 为何通过."""

import sys
from pathlib import Path
import cv2, numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from core.utils import CENTERS_3D
from core.modules.geometry_pnp_color import _check_centers_visible

print("CENTERS_3D:")
names = ['U','D','F','B','L','R']
for i in range(6):
    print(f"  [{i}] {names[i]}: {CENTERS_3D[i]}")

# f187 P3P initial rvec
rvec = np.array([-1.0766, -0.81683, 0.10072]).reshape(3, 1)
R, _ = cv2.Rodrigues(rvec)

print("\n逐个面手工计算 cam_normal.z:")
for pid in [1, 5]:  # D, R
    ln = CENTERS_3D[pid] / 1.5
    cn = R @ ln
    print(f"  {names[pid]}: CENTERS_3D={CENTERS_3D[pid]}, local_normal={ln}, cam_z={cn[2]:+.4f}")

print()
centers_dict = {1: np.array([1999., 969.]), 5: np.array([1924., 1272.])}
result = _check_centers_visible(rvec, centers_dict)
print(f"_check_centers_visible = {result}")
