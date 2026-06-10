"""测试 f108 的不同面分配组合."""

import sys
from pathlib import Path
import cv2, numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from core.types import FrameObservation
from core.utils import CENTERS_3D
from core.modules.detector_yolo import YOLODetector
from core.modules.geometry_pnp_color import identify_centers_by_color, _check_centers_visible

VIDEO = "/Users/tcy/Documents/God_s_EyE/finaltest.MOV"
KP_MODEL = _ROOT / "models" / "keypoint_detection" / "keydetection.pt"
COLOR_STATS = _ROOT / "test" / "color_analysis" / "mahal_params.json"
K = np.array([[2700, 0, 1920], [0, 2700, 1080], [0, 0, 1]], dtype=np.float64)

detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")

cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, 108)
ret, img_bgr = cap.read()
obs = FrameObservation(frame_id=108, image_bgr=img_bgr,
                       image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
detector.process(obs)

H, W = img_bgr.shape[:2]
centers_2d = np.asarray(obs.centers_2d, dtype=np.float64) if obs.centers_2d is not None else np.zeros((0,2))

# 识别结果
centers_dict = identify_centers_by_color(img_bgr, centers_2d, str(COLOR_STATS), verbose=False)

FACE_NAMES = ['U','D','F','B','L','R']

print("YOLO 中心点位置:")
for i, (cx, cy) in enumerate(centers_2d):
    print(f"  center[{i}] @ ({cx:.0f}, {cy:.0f})")

print("\n颜色识别结果 (原始):")
for pid, coord in sorted(centers_dict.items()):
    print(f"  {pid} ({FACE_NAMES[pid]}): ({coord[0]:.0f}, {coord[1]:.0f})")

# coord_to_idx 映射
pts_list = list(centers_2d)
coord_to_idx = {}
for pid, coord in centers_dict.items():
    for i, pt in enumerate(pts_list):
        if np.allclose(pt, coord):
            coord_to_idx[pid] = i
            break

print(f"\ncoord_to_idx: {coord_to_idx}")

# 基于 sol[0] 的投影启发: F 投影到 center[0] 的位置
# 尝试替代的面分配
ALT_ASSIGNMENTS = [
    # (名称, {phys_id: center_index})
    ("原始: R-D-U", {5: coord_to_idx[5], 1: coord_to_idx[1], 0: coord_to_idx[0]}),
    ("替代: F-D-U", {2: coord_to_idx[5], 1: coord_to_idx[1], 0: coord_to_idx[0]}),
    ("替代: F-R-D", {2: coord_to_idx[5], 5: coord_to_idx[1], 1: coord_to_idx[0]}),
    ("替代: R-F-D", {5: coord_to_idx[5], 2: coord_to_idx[1], 1: coord_to_idx[0]}),
    ("替代: F-R-U", {2: coord_to_idx[5], 5: coord_to_idx[1], 0: coord_to_idx[0]}),
    ("真值: R-D-B (蓝)", {5: coord_to_idx[5], 1: coord_to_idx[1], 3: coord_to_idx[0]}),
]

for name, assign in ALT_ASSIGNMENTS:
    print(f"\n=== {name} ===")
    alt_dict = {pid: centers_2d[idx] for pid, idx in assign.items()}
    print(f"  面分配: {' '.join(FACE_NAMES[p] for p in alt_dict)}")

    pts_3d = np.array([CENTERS_3D[pid] for pid in alt_dict.keys()], dtype=np.float64)
    pts_2d_arr = np.array([alt_dict[pid] for pid in alt_dict.keys()], dtype=np.float64)

    ret, rvecs, tvecs = cv2.solveP3P(pts_3d, pts_2d_arr, K, None, cv2.SOLVEPNP_P3P)
    print(f"  P3P 返回 {len(rvecs)} 个解")

    any_pass = False
    for si, (rv, tv) in enumerate(zip(rvecs, tvecs)):
        ok = _check_centers_visible(rv, alt_dict)
        if ok:
            any_pass = True
            R, _ = cv2.Rodrigues(rv)
            print(f"  sol[{si}]: ✓ PASS _check_centers_visible")
            for pid in alt_dict.keys():
                nz = (R @ (CENTERS_3D[pid] / 1.5))[2]
                print(f"    {FACE_NAMES[pid]}: n·cam_z = {nz:+.4f}")
            all_centers_3d = np.array([(0,0,1.5),(0,0,-1.5),(0,1.5,0),(0,-1.5,0),(-1.5,0,0),(1.5,0,0)], dtype=np.float64)
            proj, _ = cv2.projectPoints(all_centers_3d, rv, tv, K, None)
            proj = proj.reshape(-1, 2)
            for fi in range(6):
                marker = " ← 检测" if fi in alt_dict else ""
                print(f"    {FACE_NAMES[fi]}: proj=({proj[fi,0]:+.0f},{proj[fi,1]:+.0f}){marker}")

    if not any_pass:
        print(f"  所有解被 _check_centers_visible 拒绝")
        for si, (rv, tv) in enumerate(zip(rvecs, tvecs)):
            R, _ = cv2.Rodrigues(rv)
            fails = []
            for pid in alt_dict.keys():
                nz = (R @ (CENTERS_3D[pid] / 1.5))[2]
                if nz >= -1e-4:
                    fails.append(FACE_NAMES[pid])
            print(f"  sol[{si}]: 拒绝 ({', '.join(fails)} 面朝后)")

cap.release()
