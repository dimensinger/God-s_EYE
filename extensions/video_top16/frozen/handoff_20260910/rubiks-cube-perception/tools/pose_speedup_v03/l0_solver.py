"""Four retrieved proposals followed by the existing checked local refinement."""
import time

import cv2
import numpy as np

from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.pose_mixed_joint.candidate_helpers import select, state
from tools.pose_mixed_joint.geometry_adapter import geometry
from tools.pose_mixed_joint.mixed_refine import refine_mixed_state
from tools.pose_speedup_v01.surface_guard import SurfaceGuard
from tools.pose_speedup_v02 import layer_geometry, visibility_prepared
from tools.top64_uniform_error.solver import _item, _legal

from .l0_retrieval import Index


def predict(record, index: Index):
    started = time.perf_counter()
    boxes = record.get("observed_rois", [])
    if len(boxes) != 1:
        return dict(candidates=[], status="UNSUPPORTED_ROI_COUNT",
                    timings=dict(total_ms=1000*(time.perf_counter()-started)))
    sub = sub_observation(record, boxes[0])
    v = np.asarray(sub["vertices_xy"], float).reshape(-1, 2)
    c = np.asarray(sub["centers_xy"], float).reshape(-1, 2)
    K = np.asarray(sub["K"], float)
    g = geometry()
    proposals = index.propose(record, top=4)
    pool = []
    counts = dict(retrieval_proposals=len(proposals), initial_full_checks=0,
                  refined_starts=0, refinement_evaluations=0, final_checks=0)
    guard = SurfaceGuard()
    token = ACTIVE_IMAGE.set(tuple(sub["image_size"]))
    try:
        with layer_geometry.enabled(), visibility_prepared.enabled():
            for proposal in proposals:
                q = state(proposal)
                if not _legal(dict(q=q), g):
                    continue
                counts["initial_full_checks"] += 1
                try:
                    item = _item(q, v, c, K, g, "L0_retrieval", proposal["source_key"])
                except (ValueError, cv2.error, np.linalg.LinAlgError):
                    continue
                pool.append(item)
                counts["refined_starts"] += 1
                try:
                    refined = refine_mixed_state(q, v, c, K, sub["image_size"],
                                                 max_outer=2, max_nfev=8)
                except (ValueError, cv2.error, np.linalg.LinAlgError):
                    continue
                counts["refinement_evaluations"] += refined["objective_evaluations"]
                if refined["legal"] and refined["changed"]:
                    counts["final_checks"] += 1
                    try:
                        pool.append(_item(refined["q"], v, c, K, g,
                                          "L0_refined", proposal["source_key"]))
                    except (ValueError, cv2.error, np.linalg.LinAlgError):
                        pass
            output = guard.filter(select(pool), "final")
    finally:
        ACTIVE_IMAGE.reset(token)
    for rank, candidate in enumerate(output, 1):
        candidate["rank"] = rank
    return dict(candidates=output, empty_slots=16-len(output),
                status="EXPERIMENTAL" if output else "NO_SUPPORTED_PROPOSAL",
                work_counts=counts, surface_guard=guard.report(),
                timings=dict(total_ms=1000*(time.perf_counter()-started)))
