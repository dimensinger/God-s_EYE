"""Exact independent layer reuse for the original cubie occlusion mesh only."""
from contextlib import contextmanager
from functools import lru_cache
import itertools
import math
import numpy as np
from tools.a192_pose_iou_validation import candidate_visibility as visibility
from tools.a192_pose_iou_validation.scene_generator import CubieMesh, _axis_rotation

@lru_cache(maxsize=16)
def topology(axis, half):
    if axis not in (None, 'x', 'y', 'z') or not np.isfinite(half) or half <= 0:
        raise ValueError('Invalid cubie geometry')
    coords = np.asarray(list(itertools.product((-1, 0, 1), repeat=3)), np.int8)
    local = np.asarray(list(itertools.product((-half, half), repeat=3)), np.float64)
    blocks = np.stack([local + c.astype(np.float64) for c in coords])
    faces = ((4,5,7,6),(0,2,3,1),(2,6,7,3),(0,1,5,4),(1,3,7,5),(0,4,6,2))
    tri = np.asarray([t for f in faces for t in ((f[0],f[1],f[2]),(f[0],f[2],f[3]))], np.int32)
    triangles = np.concatenate([tri + cid*8 for cid in range(27)])
    owners = np.repeat(np.arange(27), 12)
    groups = {side:np.flatnonzero(coords[:, 'xyz'.index(axis)] == side)
              for side in (-1,0,1)} if axis else {0:np.arange(27)}
    for value in (blocks, triangles, owners, *groups.values()):
        value.setflags(write=False)
    return blocks, triangles, owners, groups

class LayerBuilder:
    def __init__(self, capacity=64):
        if not 1 <= capacity <= 128:
            raise ValueError('Layer capacity must be bounded')
        self.report = dict(mesh_requests=0, assemblies=0, copied_bytes=0,
            positive_requests=0, negative_requests=0, middle_requests=0,
            positive_builds=0, negative_builds=0, block_rotations=0,
            capacity_per_side=capacity, purpose='cubie_occlusion_only')
        def factory(side):
            @lru_cache(maxsize=capacity)
            def rotated(axis, angle, half):
                blocks, _, _, groups = topology(axis, half)
                rotation = _axis_rotation(axis, -side*math.radians(angle))
                values = np.stack([blocks[i] @ rotation.T for i in groups[side]])
                values.setflags(write=False)
                name = 'positive' if side == 1 else 'negative'
                self.report[name+'_builds'] += 1
                self.report['block_rotations'] += len(groups[side])
                return values
            return rotated
        self.positive = factory(1)
        self.negative = factory(-1)

    def build(self, axis, theta1, theta2, cubie_half=.48):
        if not np.isfinite([theta1, theta2]).all():
            raise ValueError('Nonfinite layer angle')
        self.report['mesh_requests'] += 1
        blocks, triangles, owners, groups = topology(axis, cubie_half)
        assembled = np.empty_like(blocks)
        assembled[groups[0]] = blocks[groups[0]]
        self.report['middle_requests'] += 1
        if axis is not None:
            self.report['positive_requests'] += 1
            self.report['negative_requests'] += 1
            assembled[groups[1]] = self.positive(axis, float(theta1), cubie_half)
            assembled[groups[-1]] = self.negative(axis, float(theta2), cubie_half)
        vertices = assembled.reshape(216, 3)
        vertices.setflags(write=False)
        self.report['assemblies'] += 1
        self.report['copied_bytes'] += vertices.nbytes
        return CubieMesh(vertices, triangles, owners)

    def finish(self):
        for name, cache in (('positive',self.positive),('negative',self.negative)):
            info = cache.cache_info()
            self.report[name+'_hits'] = info.hits
            self.report[name+'_retained'] = info.currsize
            cache.cache_clear()
        return self.report

@contextmanager
def enabled(capacity=64):
    builder = LayerBuilder(capacity); original = visibility._build_mesh
    visibility._build_mesh = builder.build
    try: yield builder.report
    finally:
        visibility._build_mesh = original; builder.finish()
