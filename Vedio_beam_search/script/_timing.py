"""临时脚本: 精细化测量 StateSync 各阶段耗时."""
import time, sys, re
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PERCEPTION_ROOT = Path(__file__).resolve().parents[2] / "rubiks-cube-perception"
sys.path.insert(0, str(PERCEPTION_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from engine.cube_state import CubeStateEngine
from beam_core.state_sync import parse_scramble
from core.types import FrameObservation
from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.bitboard_synthesizer import BitboardSynthesizer
from core.utils import refine_cube_mask, camera_matrix
from core.modules.geometry_pnp import line_angle_bucket
from core.modules.geometry_pnp_color import solve_pose_color_aware

SCRAMBLE = "L D L' D' L' F L2 D' L' D' L D L' F'"
VIDEO_PATH = str(PROJECT_ROOT / "Vedio_visualization" / "IMG_1106.MOV")
KP_MODEL = PERCEPTION_ROOT / "models" / "keypoint_detection" / "keydetection.pt"
SEG_MODEL = PERCEPTION_ROOT / "models" / "segmentation" / "seg_best.pt"
COLOR_STATS = PERCEPTION_ROOT / "test" / "color_analysis" / "mahal_params.json"

# 视频分辨率
cap = cv2.VideoCapture(VIDEO_PATH)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()
K = camera_matrix(W, H, focal_mm=13.0, sensor_h_mm=24.0)

# ---- 加载模型 ----
t0 = time.perf_counter()
detector = YOLODetector(str(KP_MODEL), conf_threshold=0.25, device="mps")
segmenter = YOLOCubeSegmenter(str(SEG_MODEL), conf_threshold=0.1, device="mps")
synthesizer = BitboardSynthesizer(K=K,
    color_stats_path=str(COLOR_STATS) if COLOR_STATS.exists() else None)
t_load = time.perf_counter() - t0

# ---- Virtual scramble ----
t0 = time.perf_counter()
moves = parse_scramble(SCRAMBLE)
engine = CubeStateEngine.solved()
engine.apply_sequence(moves)
virtual_colors = engine.get_all_facelets()
t_virtual = time.perf_counter() - t0

# ---- 视频首帧采样 (手动拆开以测量每一步) ----
t_sample = time.perf_counter()

# 读帧
cap = cv2.VideoCapture(str(VIDEO_PATH))
ret, img_bgr = cap.read()
cap.release()
img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
obs = FrameObservation(frame_id=0, image_bgr=img_bgr, image_gray=img_gray)

# A: Detector
ta = time.perf_counter()
detector.process(obs)
t_A = time.perf_counter() - ta

# B: Segmenter
tb = time.perf_counter()
segmenter.process(obs)
t_B = time.perf_counter() - tb

# Mask refine
tm = time.perf_counter()
obs.cube_mask = refine_cube_mask(obs.image_bgr, obs.cube_mask, obs.cube_bbox,
                                 corners_2d=obs.corners_2d)
# Hough lines
xb, yb, wb, hb = obs.cube_bbox
gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
masked_gray = np.where(obs.cube_mask > 0, gray, 0).astype(np.uint8)
edges = cv2.Canny(masked_gray, 40, 140)
inner = cv2.erode(obs.cube_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
edges[inner == 0] = 0
min_len = max(20, int(min(wb, hb) * 1.0 / 8))
lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=25,
                        minLineLength=min_len, maxLineGap=12)
if lines is None:
    hsegs = np.empty((0, 4), dtype=np.int32)
    hbuck = np.array([], dtype=np.int32)
else:
    hsegs = lines.reshape(-1, 4)
    hbuck = np.array([line_angle_bucket(s.astype(np.float64)) for s in hsegs], dtype=np.int32)
t_mask_hough = time.perf_counter() - tm

# C: PnP (颜色感知 solver)
tc = time.perf_counter()
sol = solve_pose_color_aware(
    obs.centers_2d, obs.corners_2d,
    hsegs.astype(np.float64) if len(hsegs) > 0 else None,
    hbuck if len(hbuck) > 0 else None,
    obs.cube_bbox,
    obs.image_bgr, K,
    mahal_params_path=str(COLOR_STATS),
    max_nfev=80,
)
t_C = time.perf_counter() - tc
obs.rvec = sol['rvec']
obs.tvec = sol['tvec']
obs.axis = sol.get('axis', 'z')
obs.theta1_deg = sol['theta1_deg']
obs.theta2_deg = sol['theta2_deg']

# D: Color
td = time.perf_counter()
synthesizer.process(obs)
t_D = time.perf_counter() - td

t_sample_total = time.perf_counter() - t_sample

# ---- 对齐与比对 ----
from beam_core.state_sync import StateSyncAgent
agent = StateSyncAgent(detector, segmenter, synthesizer, K)
observed_colors = obs.colors_array if obs.colors_array is not None else [7]*54
t0 = time.perf_counter()
geo_to_virt = agent._align_centers(observed_colors)
aligned = agent._remap_observed(observed_colors, geo_to_virt)
match_rate, n_vis, n_match, report = agent.compare(virtual_colors, observed_colors)
t_compare = time.perf_counter() - t0

# ---- 汇总 ----
print(f"模型加载:               {t_load*1000:.0f} ms")
print(f"Virtual scramble:       {t_virtual*1000:.1f} ms")
print(f"")
print(f"首帧采样 (A→D):         {t_sample_total*1000:.0f} ms")
print(f"  A: YOLO detect:       {t_A*1000:.0f} ms")
print(f"  B: YOLO seg:          {t_B*1000:.0f} ms")
print(f"  mask_refine + Hough:  {t_mask_hough*1000:.0f} ms")
print(f"  C: PnP solve_pose_color_aware: {t_C*1000:.0f} ms  <-- 瓶颈")
print(f"  D: BitboardSynthesizer: {t_D*1000:.0f} ms")
print(f"")
print(f"对齐 + 比对:            {t_compare*1000:.0f} ms")
print(f"{'='*50}")
print(f"总耗时:                 {(t_load + t_sample_total + t_compare)*1000:.0f} ms  ({t_load + t_sample_total + t_compare:.1f}s)")
print(f"")
print(f"C 模块细分:")
print(f"  n_candidates=80, top_k=8, max_nfev=40")
print(f"  -> {t_C*1000:.0f} ms, 即每个候选 ~{t_C*1000/80:.1f} ms (含 coarse scoring + LM)")
