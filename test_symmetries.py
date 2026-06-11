import numpy as np
import cv2

def generate_cube_symmetries():
    axes = [
        np.array([1, 0, 0]), np.array([-1, 0, 0]),
        np.array([0, 1, 0]), np.array([0, -1, 0]),
        np.array([0, 0, 1]), np.array([0, 0, -1])
    ]
    syms = []
    for x in axes:
        for y in axes:
            if np.dot(x, y) == 0:
                z = np.cross(x, y)
                R = np.column_stack((x, y, z))
                if np.linalg.det(R) > 0.9:
                    syms.append(R)
    return syms

syms = generate_cube_symmetries()
print(f"Generated {len(syms)} symmetries.")

rvec_prev = np.array([0.1, 0.2, 0.3])
R_prev, _ = cv2.Rodrigues(rvec_prev)

# Simulate current frame picking a random symmetry + some noise
R_sym_rand = syms[13]
R_curr_perfect = R_prev @ np.linalg.inv(R_sym_rand)
# add noise
rvec_curr, _ = cv2.Rodrigues(R_curr_perfect)
rvec_curr += np.array([0.05, -0.03, 0.02])
R_curr, _ = cv2.Rodrigues(rvec_curr)

best_R = R_curr
min_dist = float('inf')

for R_sym in syms:
    R_test = R_curr @ R_sym
    R_diff = R_prev.T @ R_test
    trace = np.trace(R_diff)
    trace = np.clip(trace, -1.0, 3.0)
    theta = np.arccos((trace - 1.0) / 2.0)
    
    if theta < min_dist:
        min_dist = theta
        best_R = R_test

print(f"Original distance to R_prev: {np.arccos(np.clip((np.trace(R_prev.T @ R_curr)-1)/2, -1, 3)):.4f} rad")
print(f"Corrected distance to R_prev: {min_dist:.4f} rad")
