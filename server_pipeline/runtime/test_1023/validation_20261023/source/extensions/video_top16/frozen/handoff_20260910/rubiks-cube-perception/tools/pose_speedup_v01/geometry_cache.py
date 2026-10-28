"""Exact per-frame mesh reuse: no angle rounding or visibility approximation."""
from contextlib import contextmanager
from functools import lru_cache
from tools.a192_pose_iou_validation import candidate_visibility as visibility

@contextmanager
def enabled(capacity=128):
    if not 1 <= capacity <= 256:
        raise ValueError('Mesh cache capacity must be bounded')
    original=visibility._build_mesh
    report={'requests':0,'hits':0,'misses':0,'capacity':capacity}
    @lru_cache(maxsize=capacity)
    def cached(axis,theta1,theta2,cubie_half):
        mesh=original(axis,theta1,theta2,cubie_half)
        for array in (mesh.vertices,mesh.triangles,mesh.cubie_ids):
            array.setflags(write=False)
        return mesh
    def build(axis,theta1,theta2,cubie_half=.48):
        report['requests']+=1
        return cached(axis,theta1,theta2,cubie_half)
    visibility._build_mesh=build
    try:
        yield report
    finally:
        visibility._build_mesh=original
        info=cached.cache_info()
        report.update(hits=info.hits,misses=info.misses,retained=info.currsize)
        cached.cache_clear()
