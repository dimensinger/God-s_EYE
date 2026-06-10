"""诊断 f108: 中心颜色 + _check_centers_visible 拒绝原因."""

import sys, json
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

# ── 1. 颜色识别 (verbose) ──
print("=== 1. 颜色识别 ===")
centers_2d = np.asarray(obs.centers_2d, dtype=np.float64) if obs.centers_2d is not None else np.zeros((0,2))
centers_dict = identify_centers_by_color(
    img_bgr, centers_2d, str(COLOR_STATS), verbose=True)

print("\ncenters_dict (phys_id → 2D):")
FACE_NAMES = ['U','D','F','B','L','R']
for pid, coord in sorted(centers_dict.items()):
    print(f"  {pid} ({FACE_NAMES[pid]}): ({coord[0]:.0f}, {coord[1]:.0f})")

# ── 2. P3P 逐解分析 ──
print("\n=== 2. P3P + _check_centers_visible ===")

pts_3d = np.array([CENTERS_3D[pid] for pid in centers_dict.keys()], dtype=np.float64)
pts_2d = np.array([centers_dict[pid] for pid in centers_dict.keys()], dtype=np.float64)

ret, rvecs, tvecs = cv2.solveP3P(pts_3d, pts_2d, K, None, cv2.SOLVEPNP_P3P)
print(f"P3P 返回 {len(rvecs)} 个解 (输入 {len(pts_3d)} 个3D-2D对应)")

for si, (rv, tv) in enumerate(zip(rvecs, tvecs)):
    R, _ = cv2.Rodrigues(rv)
    print(f"\n  sol[{si}]: rvec={rv.flatten().round(4)}")

    for pid in centers_dict.keys():
        local_normal = CENTERS_3D[pid] / 1.5
        camera_normal = R @ local_normal
        visible = camera_normal[2] < -1e-4
        info = "朝向相机" if visible else "面朝后(拒绝)"
        print(f"    {FACE_NAMES[pid]}: n·cam_z = {camera_normal[2]:+.4f}  → {info}")

    ok = _check_centers_visible(rv, centers_dict)
    print(f"    _check_centers_visible: {'PASS' if ok else 'REJECT'}")

    # 投影 6 个模型中心
    all_centers = np.array([(0,0,1.5), (0,0,-1.5), (0,1.5,0), (0,-1.5,0), (-1.5,0,0), (1.5,0,0)], dtype=np.float64)
    proj, _ = cv2.projectPoints(all_centers, rv, tv, K, None)
    proj = proj.reshape(-1, 2)
    for fi in range(6):
        px, py = proj[fi]
        in_frame = "✓" if 0 <= px < W and 0 <= py < H else "✗画面外"
        marker = " ←←← 识别中心" if fi in centers_dict else ""
        print(f"    {FACE_NAMES[fi]}: proj=({px:+.0f},{py:+.0f}) {in_frame}{marker}")

print()

# ── 3. 模拟：如果把 center[0] 改判为 Orange (L面) ──
print("=== 3. 模拟：假设 center 是 Orange(L) 而非 Red(R) ===")
# 构造一个替代的 centers_dict
alt_dict = {}
for pid, coord in centers_dict.items():
    if pid == 5:  # R → L
        alt_dict[4] = coord
    else:
        alt_dict[pid] = coord

pts_3d_alt = np.array([CENTERS_3D[pid] for pid in alt_dict.keys()], dtype=np.float64)
pts_2d_alt = np.array([alt_dict[pid] for pid in alt_dict.keys()], dtype=np.float64)

ret, rvecs2, tvecs2 = cv2.solveP3P(pts_3d_alt, pts_2d_alt, K, None, cv2.SOLVEPNP_P3P)
print(f"P3P 返回 {len(rvecs2)} 个解 (输入: {' '.join(FACE_NAMES[p] for p in alt_dict)})")

for si, (rv, tv) in enumerate(zip(rvecs2, tvecs2)):
    R, _ = cv2.Rodrigues(rv)
    print(f"\n  sol[{si}]: rvec={rv.flatten().round(4)}")

    for pid in alt_dict.keys():
        local_normal = CENTERS_3D[pid] / 1.5
        camera_normal = R @ local_normal
        visible = camera_normal[2] < -1e-4
        info = "朝向相机" if visible else "面朝后(拒绝)"
        print(f"    {FACE_NAMES[pid]}: n·cam_z = {camera_normal[2]:+.4f}  → {info}")

    ok = _check_centers_visible(rv, alt_dict)
    print(f"    _check_centers_visible: {'PASS' if ok else 'REJECT'}")

    proj, _ = cv2.projectPoints(np.array(list(CENTERS_3D.values())), rv, tv, K, None)
    proj = proj.reshape(-1, 2)
    for fi in range(6):
        px, py = proj[fi]
        in_frame = "✓" if 0 <= px < W and 0 <= py < H else "✗画面外"
        marker = " ←←←" if fi in alt_dict else ""
        print(f"    {FACE_NAMES[fi]}: proj=({px:+.0f},{py:+.0f}) {in_frame}{marker}")

cap.release()
