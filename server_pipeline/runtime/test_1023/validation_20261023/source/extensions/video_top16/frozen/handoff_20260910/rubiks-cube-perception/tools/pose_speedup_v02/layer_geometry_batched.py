"""L_exact implementation trial: same layers and order, batched block rotation."""
from contextlib import contextmanager
from functools import lru_cache
import math
import numpy as np
from .layer_geometry import LayerBuilder, topology
from tools.a192_pose_iou_validation import candidate_visibility as visibility
from tools.a192_pose_iou_validation.scene_generator import _axis_rotation

class BatchedLayerBuilder(LayerBuilder):
    def __init__(self, capacity=64):
        super().__init__(capacity)
        self.report['batch_rotation_calls'] = 0
        def factory(side):
            @lru_cache(maxsize=capacity)
            def rotated(axis, angle, half):
                blocks, _, _, groups = topology(axis, half)
                rotation = _axis_rotation(axis, -side*math.radians(angle))
                values = np.matmul(blocks[groups[side]], rotation.T)
                values.setflags(write=False)
                key = 'positive' if side == 1 else 'negative'
                self.report[key+'_builds'] += 1
                self.report['block_rotations'] += len(groups[side])
                self.report['batch_rotation_calls'] += 1
                return values
            return rotated
        self.positive, self.negative = factory(1), factory(-1)

@contextmanager
def enabled(capacity=64):
    builder = BatchedLayerBuilder(capacity)
    original = visibility._build_mesh
    visibility._build_mesh = builder.build
    try:
        yield builder.report
    finally:
        visibility._build_mesh = original
        builder.finish()
