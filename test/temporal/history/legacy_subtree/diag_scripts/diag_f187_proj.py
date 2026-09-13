"""诊断 f187: YOLO 中心点 vs 模型投影中心点的 pixel 距离."""

import sys, json
from pathlib import Path
import cv2, numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "Vedio_beam_search"))

from core.types import FrameObservation
from core.utils import CENTERS_3D, refine_cube_mask, camera_matrix
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import (
    identify_centers_by_color, solve_pose_color_aware,
)
from core.modules.geometry_pnp import line_angle_bucket

VIDEO = "/Users/tcy/Documents/God_s_EyE/finaltest.MOV"
KP_MODEL = _ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _ROOT / "test" / "color_analysis" / "mahal_params.json"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)

detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")

cap = cv2.VideoCapture(VIDEO)
cap.set(cv2.CAP_PROP_POS_FRAMES, 187)
ret, img_bgr = cap.read()
H, W = img_bgr.shape[:2]
obs = FrameObservation(frame_id=187, image_bgr=img_bgr,
                       image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
detector.process(obs)
segmenter.process(obs)

# B/C: mask + Hough
xb, yb, wb, hb = obs.cube_bbox
if obs.cube_mask is None:
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[yb:yb+hb, xb:xb+wb] = 255
    obs.cube_mask = mask
obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox,
                                  corners_2d=obs.corners_2d)
gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
edges = cv2.Canny(masked_gray, 40, 140)
inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5)))
edges[inner == 0] = 0
min_len = max(20, int(min(wb, hb) * 1.0 / 8))
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=25,
                        minLineLength=min_len, maxLineGap=12)
hsegs = lines.reshape(-1,4).astype(np.float64) if lines is not None else np.empty((0,4))
hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32) if len(hsegs)>0 else np.array([], dtype=np.int32)

# 完整解算
sol = solve_pose_color_aware(
    obs.centers_2d, obs.corners_2d,
    hsegs if len(hsegs)>0 else None,
    hbuck if len(hbuck)>0 else None,
    obs.cube_bbox, obs.image_bgr, K,
    mahal_params_path=str(COLOR_STATS),
    w_center=1.0, w_corner=1.0, max_nfev=80,
    rvec0=None, tvec0=None,
    verbose=False,
)

rvec = sol['rvec']
tvec = sol['tvec']
print(f"solve_pose result: axis={sol['axis']} theta=({sol['theta1_deg']:.1f}, {sol['theta2_deg']:.1f})")
print(f"cost={sol['cost']:.1f}\n")
if rvec is None:
    print("FAIL: 无解")
    cap.release()
    exit()

rvec = rvec.reshape(3, 1).astype(np.float64)
tvec = tvec.reshape(3, 1).astype(np.float64)
print(f"rvec = {rvec.flatten().round(4).tolist()}")
print(f"tvec = {tvec.flatten().round(4).tolist()}")
print()

# 投影 6 个模型中心到图像
FACE_NAMES = ['U','D','F','B','L','R']
all_centers_3d = np.array([CENTERS_3D[i] for i in range(6)], dtype=np.float64)
proj_all, _ = cv2.projectPoints(all_centers_3d, rvec, tvec, K, None)
proj_all = proj_all.reshape(-1, 2)

print("=== 模型中心投影 vs YOLO 检测 ===")
centers_2d = np.asarray(obs.centers_2d, dtype=np.float64) if obs.centers_2d is not None else np.zeros((0,2))

# 颜色识别结果
centers_dict, _ = identify_centers_by_color(img_bgr, centers_2d, str(COLOR_STATS), verbose=False)

for phys_id in sorted(centers_dict.keys()):
    yolo_pt = centers_dict[phys_id]
    proj_pt = proj_all[phys_id]
    dist = np.linalg.norm(yolo_pt - proj_pt)
    print(f"  {FACE_NAMES[phys_id]}: YOLO=({yolo_pt[0]:.0f},{yolo_pt[1]:.0f})  "
          f"proj=({proj_pt[0]:.0f},{proj_pt[1]:.0f})  "
          f"dist={dist:.0f}px")

# 也看看角点的投影误差
print("\n=== 角点投影 vs YOLO 检测 ===")
from core.utils import get_dynamic_corners
corners_3d = get_dynamic_corners(sol['theta1_deg'], sol['theta2_deg'], sol['axis'])
corners_yolo = np.asarray(obs.corners_2d, dtype=np.float64) if obs.corners_2d is not None else np.zeros((0,2))
proj_corners, _ = cv2.projectPoints(corners_3d.reshape(-1,3), rvec, tvec, K, None)
proj_corners = proj_corners.reshape(-1, 2)

# 找最近匹配
for i, yp in enumerate(corners_yolo):
    dists = np.linalg.norm(proj_corners - yp, axis=1)
    best_j = np.argmin(dists)
    print(f"  YOLO[{i}] ({yp[0]:.0f},{yp[1]:.0f}) ↔ "
          f"model[{best_j}] ({proj_corners[best_j,0]:.0f},{proj_corners[best_j,1]:.0f})  "
          f"dist={dists[best_j]:.0f}px")

cap.release()
