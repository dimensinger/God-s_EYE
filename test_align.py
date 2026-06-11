import numpy as np

# Mock BASE_POSITIONS
# Let's just define the 6 centers for simplicity
# U: +Z, R: +Y, F: +X, D: -Z, L: -Y, B: -X
normals = [
    np.array([0, 0, 1]),   # 0: U
    np.array([0, 1, 0]),   # 1: R
    np.array([1, 0, 0]),   # 2: F
    np.array([0, 0, -1]),  # 3: D
    np.array([0, -1, 0]),  # 4: L
    np.array([-1, 0, 0])   # 5: B
]

# Tracked colors: let's say tracked F (+X) has White (0)
# and tracked D (-Z) has Green (2).
# This means the cube was tilted up by 90 degrees around Y axis.
# Actually +X is White, -Z is Green. +Y is Red.
c_colors = [-1] * 6
c_colors[2] = 0 # F has White
c_colors[3] = 2 # D has Green

# Find n_W and n_G
idx_W = c_colors.index(0)
idx_G = c_colors.index(2)

n_W = normals[idx_W]
n_G = normals[idx_G]

print(f"n_W = {n_W}, n_G = {n_G}")

R_align = np.vstack([n_G, np.cross(n_W, n_G), n_W])
print(f"R_align = \n{R_align}")

# Let's map standard U (+Z). Where did it come from?
p_std_U = np.array([0, 0, 1])
p_orig_U = R_align.T @ p_std_U
print(f"U came from {p_orig_U}") # Should be F (+X)

p_std_F = np.array([1, 0, 0])
p_orig_F = R_align.T @ p_std_F
print(f"F came from {p_orig_F}") # Should be D (-Z)

