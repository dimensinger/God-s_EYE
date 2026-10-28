"""测试 solve_pose_color_aware prior 验证修复."""

import sys
from pathlib import Path
import numpy as np
import cv2

_PERCEPTION_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PERCEPTION_ROOT))
sys.path.insert(0, str(_PERCEPTION_ROOT / 'Vedio_beam_search'))

from core.types import FrameObservation
from core.utils import refine_cube_mask, camera_matrix
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_pnp_color import solve_pose_color_aware
from core.modules.geometry_pnp import line_angle_bucket

VIDEO_PATH = "/Users/tcy/Documents/God_s_EyE/finaltest.MOV"
KP_MODEL = _PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = _PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = _PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"
K = camera_matrix(3840, 2160, focal_mm=13.0, sensor_h_mm=24.0)

detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")

# f117 prior
rvec_f117 = np.array([[-1.8288], [-1.1131], [0.95317]], dtype=np.float64)
tvec_f117 = np.array([[-0.70266], [2.0088], [8.5054]], dtype=np.float64)

cap = cv2.VideoCapture(VIDEO_PATH)
cap.set(cv2.CAP_PROP_POS_FRAMES, 120)
ret, img_bgr = cap.read()
H, W = img_bgr.shape[:2]
obs = FrameObservation(frame_id=120, image_bgr=img_bgr,
                       image_gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
detector.process(obs)
segmenter.process(obs)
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

print("=== WITH prior (f117 rvec) ===")
sol1 = solve_pose_color_aware(
    obs.centers_2d, obs.corners_2d,
    hsegs.astype(np.float64) if len(hsegs)>0 else None,
    hbuck if len(hbuck)>0 else None,
    obs.cube_bbox, obs.image_bgr, K,
    mahal_params_path=str(COLOR_STATS),
    w_center=1.0, w_corner=1.0, max_nfev=80,
    rvec0=rvec_f117, tvec0=tvec_f117,
    verbose=True,
)
print(f"  RESULT: axis={sol1['axis']}")
print(f"  theta=({sol1['theta1_deg']:.2f}, {sol1['theta2_deg']:.2f})")
print(f"  cost={sol1['cost']:.1f} (c={sol1['cost_center']:.1f} v={sol1['cost_corner']:.1f})")
if sol1['rvec'] is not None:
    print(f"  rvec={sol1['rvec'].flatten()}")

print()
print("=== WITHOUT prior ===")
sol2 = solve_pose_color_aware(
    obs.centers_2d, obs.corners_2d,
    hsegs.astype(np.float64) if len(hsegs)>0 else None,
    hbuck if len(hbuck)>0 else None,
    obs.cube_bbox, obs.image_bgr, K,
    mahal_params_path=str(COLOR_STATS),
    w_center=1.0, w_corner=1.0, max_nfev=80,
    rvec0=None, tvec0=None,
    verbose=True,
)
print(f"  RESULT: axis={sol2['axis']}")
print(f"  theta=({sol2['theta1_deg']:.2f}, {sol2['theta2_deg']:.2f})")
print(f"  cost={sol2['cost']:.1f} (c={sol2['cost_center']:.1f} v={sol2['cost_corner']:.1f})")
if sol2['rvec'] is not None:
    print(f"  rvec={sol2['rvec'].flatten()}")

cap.release()
