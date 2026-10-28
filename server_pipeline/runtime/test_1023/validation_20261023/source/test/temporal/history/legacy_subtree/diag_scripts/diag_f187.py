"""诊断 f187: 位姿解算为何爆."""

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
    identify_centers_by_color, _check_centers_visible,
    solve_pose_color_aware,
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

n_c = len(obs.centers_2d) if obs.centers_2d is not None else 0
n_v = len(obs.corners_2d) if obs.corners_2d is not None else 0
print(f"=== f187 === centers={n_c} corners={n_v}")
if obs.centers_2d is not None and len(obs.centers_2d) > 0:
    print(f"centers_2d: {obs.centers_2d}")
if obs.corners_2d is not None and len(obs.corners_2d) > 0:
    print(f"corners_2d: {obs.corners_2d}")

centers_2d = np.asarray(obs.centers_2d, dtype=np.float64) if obs.centers_2d is not None else np.zeros((0,2))

# ── 1. 颜色识别 ──
print("\n=== 1. 颜色识别 ===")
centers_dict, low_conf = identify_centers_by_color(img_bgr, centers_2d, str(COLOR_STATS), verbose=True)
FACE_NAMES = ['U','D','F','B','L','R']
print(f"\n低置信度: {set(FACE_NAMES[p] for p in low_conf) if low_conf else '无'}")

# ── B/C: mask + Hough + full solve ──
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
if lines is None:
    hsegs = np.empty((0,4), dtype=np.int32)
    hbuck = np.array([], dtype=np.int32)
else:
    hsegs = lines.reshape(-1,4)
    hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32)
print(f"\nHough lines: {len(hsegs)}")

# ── 2. 完整解算 ──
print("\n=== 2. solve_pose_color_aware ===")
sol = solve_pose_color_aware(
    obs.centers_2d, obs.corners_2d,
    hsegs.astype(np.float64) if len(hsegs)>0 else None,
    hbuck if len(hbuck)>0 else None,
    obs.cube_bbox, obs.image_bgr, K,
    mahal_params_path=str(COLOR_STATS),
    w_center=1.0, w_corner=1.0, max_nfev=80,
    rvec0=None, tvec0=None,
    verbose=True,
)
print(f"\naxis={sol['axis']} theta=({sol.get('theta1_deg',0):.1f}, {sol.get('theta2_deg',0):.1f})")
print(f"cost={sol['cost']:.1f} c={sol['cost_center']:.1f} v={sol['cost_corner']:.1f}")
if sol['rvec'] is not None:
    print(f"rvec={sol['rvec'].flatten()}")

cap.release()
