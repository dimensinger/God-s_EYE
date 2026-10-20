"""Pure coordinate helpers. No runtime patch or altered candidate selection."""
import numpy as np

Q = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
K0 = np.array([[1400., 0., 960.], [0., 1400., 540.], [0., 0., 1.]])

def bridge_matrix(original_K, original_wh):
    K = np.asarray(original_K, dtype=float)
    width, height = original_wh
    # Continuous coordinate convention matches the supplied cloud script.
    A = np.array([[0., 1., 0.], [-1., 0., float(width)], [0., 0., 1.]])
    Krot = np.array([[K[1, 1], 0., K[1, 2]],
                     [0., K[0, 0], width - K[0, 2]], [0., 0., 1.]])
    return K0 @ np.linalg.inv(Krot) @ A

def apply(points, matrix):
    points = np.asarray(points, dtype=float)
    homogeneous = np.c_[points, np.ones(len(points))] @ np.asarray(matrix).T
    return homogeneous[:, :2] / homogeneous[:, 2:]

def full_image_polygon(original_K, original_wh):
    width, height = original_wh
    return apply([[0., 0.], [width, 0.], [width, height], [0., height]],
                 bridge_matrix(original_K, original_wh))

def original_pose(rotation_canonical, translation_canonical):
    return Q.T @ rotation_canonical, Q.T @ translation_canonical

def original_image_contains(canonical_points, original_K, original_wh, margin=0.):
    """Actual image extent; intentionally independent of the frozen 80% rule."""
    xy = apply(canonical_points, np.linalg.inv(bridge_matrix(original_K, original_wh)))
    width, height = original_wh
    return ((xy[:, 0] >= margin) & (xy[:, 0] < width - margin) &
            (xy[:, 1] >= margin) & (xy[:, 1] < height - margin))
