import sys
import os
sys.path.append('d:/魔方打乱识别/God-s_EYE-color-aware-solver')
import cv2
import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from core.modules.geometry_solver import PnPGeometrySolver
from core.modules.color_accumulator import TemporalColorAccumulator, STD_LAB_PALETTE, COLOR_ORDER, UNKNOWN
from core.utils.cube_model import BASE_POSITIONS
from core.pipeline import PerceptionPipeline as Pipeline

video_path = 'd:/魔方打乱识别/test video/测试样本.mp4'

# Extract frame 150
cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_POS_FRAMES, 150)
ret, frame = cap.read()
if not ret:
    print("Could not read frame 150")
    sys.exit(1)

# Run pipeline up to frame 150
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
pipeline = Pipeline(camera_matrix=np.array([[1000, 0, 360], [0, 1000, 640], [0, 0, 1]], dtype=float), dist_coeffs=np.zeros(5))
# Force geometry solver to not use temporal
pipeline.geom_solver = PnPGeometrySolver(pipeline.camera_matrix, pipeline.dist_coeffs)
pipeline.color_acc = TemporalColorAccumulator()

obs_list = []
for i in range(151):
    ret, f = cap.read()
    if not ret:
        break
    obs = pipeline.geom_solver.process(f)
    if obs is not None:
        obs_list.append(obs)

if len(obs_list) == 0:
    print("No observations!")
    sys.exit(1)

# Process session up to this point to get alignment
acc = pipeline.color_acc
facelet_samples = {i: [] for i in range(54)}
for obs in obs_list:
    if not hasattr(obs, 'facelet_lab') or obs.facelet_vis_mask is None:
        continue
    for i in range(54):
        if obs.facelet_vis_mask[i]:
            lab = obs.facelet_lab[i]
            conf = obs.facelet_confidences[i]
            facelet_samples[i].append((lab, conf))

consolidated_lab = np.zeros((54, 3), dtype=np.float32)
consolidated_vis = np.zeros(54, dtype=bool)
consolidated_conf = np.zeros(54, dtype=np.float32)

for i in range(54):
    samples = facelet_samples[i]
    if len(samples) > 0:
        labs = np.array([s[0] for s in samples])
        confs = np.array([s[1] for s in samples])
        consolidated_lab[i] = np.median(labs, axis=0)
        consolidated_conf[i] = np.mean(confs)
        consolidated_vis[i] = True

R_best = acc._find_best_orientation(consolidated_lab, consolidated_vis)

# Now, map frame 150's visible facelets
last_obs = obs_list[-1]
frame_150_colors = ['#808080'] * 54  # Gray default

HEX_MAP_STD = {
    0: "#FFFFFF",
    1: "#FFD500",
    2: "#009E60",
    3: "#0051BA",
    4: "#C41E3A",
    5: "#FF5800"
}

if hasattr(last_obs, 'facelet_lab') and last_obs.facelet_vis_mask is not None:
    for i in range(54):
        # We want to know what color is at STANDARD position i.
        # Standard position i corresponds to physical tracked position j
        # where p_orig = R_best.T @ BASE_POSITIONS[i], and j is closest in BASE_POSITIONS.
        p_orig = R_best.T @ BASE_POSITIONS[i]
        diffs = BASE_POSITIONS - p_orig
        dists = np.sum(diffs ** 2, axis=1)
        j = int(np.argmin(dists))
        
        if last_obs.facelet_vis_mask[j]:
            lab = last_obs.facelet_lab[j]
            # Match to nearest WCA color
            best_c = 0
            best_d = float('inf')
            for c_id in COLOR_ORDER:
                d = np.sum(((lab - STD_LAB_PALETTE[c_id]) * np.array([0.5, 1.0, 1.0])) ** 2)
                if d < best_d:
                    best_d = d
                    best_c = c_id
            frame_150_colors[i] = HEX_MAP_STD[best_c]

# Draw the 6-face net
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
            color = frame_150_colors[idx]
            rect = patches.Rectangle((ox + c, oy + (2-r)), 1, 1, facecolor=color, edgecolor='black', linewidth=2)
            ax.add_patch(rect)

plt.xlim(0, 12)
plt.ylim(0, 9)
plt.tight_layout()
plt.savefig('d:/魔方打乱识别/net_frame_5s.png', dpi=150)
print('Saved net_frame_5s.png')
