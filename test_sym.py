import sys
sys.path.append('d:/魔方打乱识别/God-s_EYE-color-aware-solver')
import numpy as np
from core.utils.cube_model import BASE_POSITIONS
import json
from scipy.optimize import linear_sum_assignment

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
                R = np.vstack([nx, ny, nz]).T
                if np.linalg.det(R) > 0:
                    syms.append(R)
    return syms

print(f'Generated {len(generate_symmetries())} symmetries')
