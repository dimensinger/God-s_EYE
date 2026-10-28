"""Separate point proposals without discarding the configured reserve pool.

Confidence is a detector score, not position uncertainty or geometric proof.
This module makes no pose acceptance decision.
"""
import math


def partition_points(points, *, center_threshold, vertex_threshold, reserve_threshold=.25):
    thresholds={'center':center_threshold,'vertex':vertex_threshold}
    if not all(math.isfinite(v) and 0<=v<=1 for v in [reserve_threshold,*thresholds.values()]):
        raise ValueError('confidence thresholds must lie in [0,1]')
    if min(thresholds.values())<reserve_threshold:
        raise ValueError('primary thresholds cannot be below the reserve threshold')
    primary=[];reserve=[]
    for point in points:
        kind=point['kind'];score=float(point['confidence']);xy=point['xy_full']
        if kind not in thresholds or not math.isfinite(score) or not 0<=score<=1:
            raise ValueError('unknown class or invalid confidence')
        if len(xy)!=2 or not all(math.isfinite(v) for v in xy):
            raise ValueError('finite original-image point coordinates required')
        if score<=reserve_threshold:
            continue
        copied={**point,'xy_full':list(xy)}
        (primary if score>thresholds[kind] else reserve).append(copied)
    return {'primary':primary,'reserve':reserve}
