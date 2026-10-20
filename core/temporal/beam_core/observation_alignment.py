"""Convert observed model-frame colors to engine coordinates without state priors.

Orientation is inferred solely from observed center colors. A cached sigma may
confirm this inference but may never resolve ambiguous center observations.
Known colors, including errors, are permuted unchanged; no cube state is solved.
"""
from functools import lru_cache
from itertools import permutations, product

import numpy as np

from core.shared.cube_model import BASE_POSITIONS

_FACE_NORMALS = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0],
                          [0, 0, -1], [0, -1, 0], [-1, 0, 0]], dtype=int)
_CENTER_INDICES = np.arange(4, 54, 9)
_FACE_COLORS = np.array([0, 4, 2, 1, 5, 3], dtype=np.uint8)
_UNKNOWN = 7


@lru_cache(maxsize=1)
def _rotations():
    """The 24 orientation-preserving signed axis permutations."""
    rotations = []
    for axes in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            sigma = np.zeros((3, 3), dtype=int)
            sigma[np.arange(3), axes] = signs
            if round(np.linalg.det(sigma)) == 1:
                rotations.append(sigma)
    return tuple(rotations)


def body_to_engine_permutation(sigma):
    """Return engine destination for each body facelet; D convention applied once."""
    sigma = np.asarray(sigma, dtype=float)
    if (sigma.shape != (3, 3) or not np.all(np.isfinite(sigma))
            or not any(np.allclose(sigma, s, atol=1e-8, rtol=0) for s in _rotations())):
        raise ValueError('sigma must be one of the 24 proper cube rotations')
    transformed = (sigma @ BASE_POSITIONS.T).T
    distances = np.linalg.norm(transformed[:, None, :] - BASE_POSITIONS[None, :, :], axis=2)
    geometry_indices = distances.argmin(axis=1)
    if (not np.all(distances[np.arange(54), geometry_indices] < 1e-8)
            or len(set(geometry_indices.tolist())) != 54):
        raise ValueError('cube rotation does not produce a 54-facelet bijection')
    geometry_to_engine = np.arange(54)
    geometry_to_engine[27:30], geometry_to_engine[33:36] = (
        geometry_to_engine[33:36].copy(), geometry_to_engine[27:30].copy())
    return geometry_to_engine[geometry_indices]


def align_body_colors(colors, *, cached_sigma=None):
    """Return (engine colors, observed indices, diagnostics).

    Insufficient/contradictory centers or a conflicting cached sigma are explicit
    rejected alignments: the returned target is UNKNOWN and no indices are used.
    The raw input and cache are never modified. No state/path/endpoint is accepted.

    Visibility is the actual known-color observation mask, permuted with colors.
    Module D already samples visible stickers. A second static-pose face filter
    would both mix coordinate frames and discard legitimate partial-turn samples.
    """
    raw = np.asarray(colors)
    if raw.shape != (54,) or not np.all(np.isin(raw, [0, 1, 2, 3, 4, 5, 7])):
        raise ValueError('expected 54 observed colors with IDs 0..5 or UNKNOWN=7')
    raw = raw.astype(np.uint8)
    center_colors = raw[_CENTER_INDICES]
    known_centers = center_colors != _UNKNOWN
    matching = []
    for sigma in _rotations():
        transformed_normals = (sigma @ _FACE_NORMALS.T).T
        physical_faces = np.argmax(transformed_normals @ _FACE_NORMALS.T, axis=1)
        layout = _FACE_COLORS[physical_faces]
        if np.all(layout[known_centers] == center_colors[known_centers]):
            matching.append(sigma)
    diagnostics = {
        'status': 'ok', 'sigma_source': 'unique_observed_centers',
        'center_colors': center_colors.tolist(),
        'known_center_count': int(known_centers.sum()),
        'rotation_candidate_count': len(matching),
        'known_input_count': int((raw != _UNKNOWN).sum()),
        'known_output_count': 0,
        'cached_sigma_present': cached_sigma is not None,
    }
    rejected = (np.full(54, _UNKNOWN, dtype=np.uint8), [], diagnostics)
    if len(matching) != 1:
        diagnostics['status'] = ('ambiguous_center_orientation' if matching
                                  else 'inconsistent_center_orientation')
        diagnostics['sigma_source'] = None
        return rejected
    sigma = matching[0]
    if cached_sigma is not None:
        try:
            cached = np.asarray(cached_sigma, dtype=float)
            body_to_engine_permutation(cached)
        except (ValueError, TypeError):
            diagnostics['status'] = 'invalid_cached_sigma'
            return rejected
        if not np.allclose(cached, sigma, atol=1e-8, rtol=0):
            diagnostics['status'] = 'cached_sigma_conflict'
            return rejected
    permutation = body_to_engine_permutation(sigma)
    target = np.full(54, _UNKNOWN, dtype=np.uint8)
    target[permutation] = raw
    visible = np.flatnonzero(target != _UNKNOWN).tolist()
    diagnostics.update(sigma=sigma.tolist(), body_to_engine=permutation.tolist(),
                       known_output_count=len(visible))
    return target, visible, diagnostics
