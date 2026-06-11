import sys
sys.path.append('d:/魔方打乱识别/God-s_EYE-color-aware-solver')
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from core.modules.detector_yolo import YOLODetector
from core.modules.segmenter_hand import YOLOCubeSegmenter
from core.modules.geometry_solver import PnPGeometrySolver
from core.modules.color_accumulator import TemporalColorAccumulator, STD_LAB_PALETTE, COLOR_ORDER, UNKNOWN
from core.modules.relation_tracker import MultiFaceRelationTracker
from core.modules.grid_sampler import StickerGridSampler
from core.modules.quality_selector import FrameQualitySelector
from core.pipeline import PerceptionPipeline
from core.utils.cube_model import BASE_POSITIONS
from core.types import FrameObservation

# Load models
print("Loading models...")
detector = YOLODetector("d:/魔方打乱识别/models/models/keypoint_detection/keydetection.pt")
hand_segmenter = YOLOCubeSegmenter("d:/魔方打乱识别/models/models/segmentation/seg_best.pt")

cap = cv2.VideoCapture("d:/魔方打乱识别/test video/测试样本.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
camera_matrix = np.array([
    [1000, 0, w/2],
    [0, 1000, h/2],
    [0, 0, 1]
], dtype=float)

solver = PnPGeometrySolver(camera_matrix, np.zeros(5))
tracker = MultiFaceRelationTracker()
sampler = StickerGridSampler(camera_matrix, np.zeros(5))
quality_selector = FrameQualitySelector()

pipeline = PerceptionPipeline(
    detector=detector,
    hand_segmenter=hand_segmenter,
    quality_selector=quality_selector,
    relation_tracker=tracker,
    geometry_solver=solver,
    grid_sampler=sampler
)

# Go to 5 seconds
cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * 5))
ret, frame = cap.read()
if not ret:
    print("Failed to read frame")
    sys.exit(1)

cv2.imwrite('d:/魔方打乱识别/frame_5s.png', frame)

# Process frame
image_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
obs = FrameObservation(frame_id=150, image_bgr=frame, image_gray=image_gray)
obs = pipeline.process_frame(obs)

if obs is None or not hasattr(obs, 'facelet_lab') or obs.facelet_vis_mask is None:
    print("No valid observation")
    sys.exit(1)

# Find best orientation for this frame alone
acc = TemporalColorAccumulator()
R_best = acc._find_best_orientation(obs.facelet_lab, obs.facelet_vis_mask)

# Map visible facelets
HEX_MAP_STD = {
    0: "#FFFFFF",
    1: "#FFD500",
    2: "#009E60",
    3: "#0051BA",
    4: "#C41E3A",
    5: "#FF5800"
}

frame_colors = ['#808080'] * 54
for i in range(54):
    p_orig = R_best.T @ BASE_POSITIONS[i]
    diffs = BASE_POSITIONS - p_orig
    dists = np.sum(diffs ** 2, axis=1)
    j = int(np.argmin(dists))
    
    if obs.facelet_vis_mask[j]:
        lab = obs.facelet_lab[j]
        # Match to nearest WCA color
        best_c = 0
        best_d = float('inf')
        for c_id in COLOR_ORDER:
            d = np.sum(((lab - STD_LAB_PALETTE[c_id]) * np.array([0.5, 1.0, 1.0])) ** 2)
            if d < best_d:
                best_d = d
                best_c = c_id
        frame_colors[i] = HEX_MAP_STD[best_c]

# Draw the net
fig, ax = plt.subplots(figsize=(12, 9))
ax.set_aspect('equal')
ax.axis('off')

offsets = {
    'U': (3, 6, 0),
    'R': (6, 3, 9),
    'F': (3, 3, 18),
    'D': (3, 0, 27),
    'L': (0, 3, 36),
    'B': (9, 3, 45)
}

for face_name, (ox, oy, start_idx) in offsets.items():
    reverse_rows = (face_name == 'D')
    for r in range(3):
        row_idx = 2 - r if reverse_rows else r
        for c in range(3):
            idx = start_idx + row_idx * 3 + c
            color = frame_colors[idx]
            rect = patches.Rectangle((ox + c, oy + (2-r)), 1, 1, facecolor=color, edgecolor='black', linewidth=2)
            ax.add_patch(rect)

plt.xlim(0, 12)
plt.ylim(0, 9)
plt.tight_layout()
plt.savefig('d:/魔方打乱识别/net_frame_5s.png', dpi=150)
print('Saved net_frame_5s.png')
