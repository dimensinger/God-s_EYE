import sys
sys.path.append('d:/魔方打乱识别/God-s_EYE-color-aware-solver')
import numpy as np
from core.utils.cube_model import BASE_POSITIONS
import json
from scipy.optimize import linear_sum_assignment
from collections import Counter

# Standard WCA colors mapping for U, R, F, D, L, B
W, Y, G, B, R, O = 0, 1, 2, 3, 4, 5
STD_FACES = [W, R, G, Y, O, B]

def _build_std_lab_palette():
    wca_bgr = {
        W: np.array([232.0, 223.0, 223.0], dtype=np.float32),
        Y: np.array([  9.0, 227.0, 233.0], dtype=np.float32),
        G: np.array([ 27.0, 165.0,  72.0], dtype=np.float32),
        B: np.array([167.0,  90.0,  44.0], dtype=np.float32),
        R: np.array([ 42.0,  45.0, 207.0], dtype=np.float32),
        O: np.array([ 33.0,  84.0, 255.0], dtype=np.float32),
    }
    palette = {}
    import cv2
    for cid, bgr in wca_bgr.items():
        img = bgr.reshape(1, 1, 3) / 255.0
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).reshape(3)
        palette[cid] = lab
    return palette

STD_LAB_PALETTE = _build_std_lab_palette()

def generate_symmetries():
    normals = [
        np.array([0, 0, 1]),   # U: +Z
        np.array([0, 1, 0]),   # R: +Y
        np.array([1, 0, 0]),   # F: +X
        np.array([0, 0, -1]),  # D: -Z
        np.array([0, -1, 0]),  # L: -Y
        np.array([-1, 0, 0])   # B: -X
    ]
    syms = []
    for nx in normals:
        for ny in normals:
            if np.abs(np.dot(nx, ny)) < 1e-5:
                nz = np.cross(nx, ny)
                R_mat = np.vstack([nx, ny, nz]).T
                if np.linalg.det(R_mat) > 0:
                    syms.append(R_mat)
    return syms

syms = generate_symmetries()

# Suppose we have the facelets_lab array. Since I don't have it easily from the session JSON,
# I will just use the FINAL colors output from session_57bf3a7a and map them to standard LAB to test the concept.
with open('d:/魔方打乱识别/test_sessions/session_57bf3a7a/final_cube_state.json', 'r') as f:
    data = json.load(f)

learned_centers_dict = data['learned_centers']
learned_centers = np.array([learned_centers_dict[str(i)] for i in range(6)])

# Reconstruct mock facelets_lab from final_colors
final_colors = data['final_colors']
facelets_lab = np.array([learned_centers[c] for c in final_colors])

center_indices = [4, 13, 22, 31, 40, 49]

# Find best symmetry
best_sym = None
best_cost = float('inf')
LAB_WEIGHTS = np.array([0.5, 1.0, 1.0], dtype=np.float32)

for R_mat in syms:
    cost = 0.0
    for i, std_c in enumerate(STD_FACES):
        std_idx = center_indices[i]
        p_std = BASE_POSITIONS[std_idx]
        p_orig = R_mat.T @ p_std
        
        # Find which index in BASE_POSITIONS corresponds to p_orig
        diffs = BASE_POSITIONS - p_orig
        dists = np.sum(diffs ** 2, axis=1)
        j = int(np.argmin(dists))
        
        diff = (facelets_lab[j] - STD_LAB_PALETTE[std_c]) * LAB_WEIGHTS
        cost += np.sum(diff ** 2)
        
    if cost < best_cost:
        best_cost = cost
        best_sym = R_mat

print(f"Best cost: {best_cost}")
print(f"Best symmetry:\n{best_sym}")

# Now apply best symmetry to all 54 facelets
aligned_colors = [7] * 54
for i in range(54):
    p_std = BASE_POSITIONS[i]
    p_orig = best_sym.T @ p_std
    diffs = BASE_POSITIONS - p_orig
    dists = np.sum(diffs ** 2, axis=1)
    j = int(np.argmin(dists))
    aligned_colors[i] = final_colors[j]

print("Centers after alignment:")
for i, std_c in enumerate(STD_FACES):
    c_idx = center_indices[i]
    print(f"Face {i} (std {std_c}): {aligned_colors[c_idx]}")
