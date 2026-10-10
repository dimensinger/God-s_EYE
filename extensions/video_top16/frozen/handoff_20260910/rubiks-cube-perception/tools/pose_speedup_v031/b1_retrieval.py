"""Observation-only 32-template screening, at most four real refinement starts."""
from __future__ import annotations

import time

import numpy as np

from tools.a192_pose_iou_validation.robust_d4_refine import project_state
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.pose_mixed_joint.candidate_helpers import state
from tools.pose_mixed_joint.geometry_adapter import geometry
from tools.pose_speedup_v03.l0_retrieval import Index
from tools.top64_uniform_error.solver import _legal

SUPPORT_RADIUS_PX = 5.0


def cheap_score(proposal, v, c, K, g):
    q = state(proposal)
    if not _legal(dict(q=q), g):
        return None
    projected_v, projected_c = project_state(q, K, g)
    correct = 0
    residual = 0.
    for observed, projected in ((v, projected_v), (c, projected_c)):
        if not len(observed):
            continue
        distance = np.linalg.norm(observed[:, None]-projected[None, :], axis=2).min(axis=1)
        correct += int(np.count_nonzero(distance <= SUPPORT_RADIUS_PX))
        residual += float(np.minimum(distance, SUPPORT_RADIUS_PX).sum())
    return dict(proposal=proposal, support=correct, residual=residual,
                projected_v=projected_v, projected_c=projected_c)


class B1Index(Index):
    def __init__(self, path):
        super().__init__(path)
        self.last_trace = None

    def propose(self, record, top=4):
        if top != 4:
            raise ValueError("B1 fixes at most four refinement starts")
        started = time.perf_counter()
        nearest = super().propose(record, top=32)
        retrieval_ms = 1000*(time.perf_counter()-started)
        boxes = record.get("observed_rois", [])
        if len(boxes) != 1:
            self.last_trace = dict(nearest_count=len(nearest), screened=[], selected=[],
                                   elapsed_ms=1000*(time.perf_counter()-started))
            return []
        sub = sub_observation(record, boxes[0])
        v = np.asarray(sub["vertices_xy"], float).reshape(-1, 2)
        c = np.asarray(sub["centers_xy"], float).reshape(-1, 2)
        K = np.asarray(sub["K"], float)
        g = geometry()
        scored = []
        attempts = []
        for proposal in nearest:
            try:
                result = cheap_score(proposal, v, c, K, g)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                result = None
                reason = type(exc).__name__
            else:
                reason = "OK" if result is not None else "ILLEGAL_DEPTH"
            attempts.append(dict(source_key=proposal["source_key"],
                                 retrieval_rank=proposal["rank"],
                                 retrieval_distance=proposal["retrieval_distance"],
                                 migrated_state=dict(rvec=proposal["rvec"],tvec=proposal["tvec"],
                                                     theta1_deg=proposal["theta1_deg"],
                                                     theta2_deg=proposal["theta2_deg"],axis="z"),
                                 support=None if result is None else result["support"],
                                 residual=None if result is None else result["residual"],
                                 reason=reason))
            if result is not None:
                scored.append(result)
        scored.sort(key=lambda x: (-x["support"], x["residual"],
                                   x["proposal"]["retrieval_distance"],
                                   x["proposal"]["source_key"]))
        selected = scored[:top]
        output = [x["proposal"] for x in selected]
        self.last_trace = dict(nearest_count=len(nearest), screened=attempts,
                               selected=[x["source_key"] for x in output],
                               duplicates=[], scored_count=len(scored),
                               selection_order=[x["proposal"]["source_key"] for x in scored],
                               retrieval_ms=retrieval_ms,
                               screening_and_ranking_ms=1000*(time.perf_counter()-started)-retrieval_ms,
                               elapsed_ms=1000*(time.perf_counter()-started),
                               policy=dict(support_radius_px=SUPPORT_RADIUS_PX,
                                           duplicate_removal="disabled_until_full_surface_equivalence_is_proven",
                                           separate_point_classes=True,
                                           cheap_matching_may_reuse_model_points=True))
        return output
