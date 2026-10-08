"""Convert fresh unordered detections without inventing physical identities."""
from __future__ import annotations


def to_pose_candidates(perception_result, *, sigma_reference_px):
    from core.pose.observations import isotropic_candidate
    if perception_result.get("source") != "fresh":
        raise ValueError("this adapter only consumes fresh detector evidence")
    if any(perception_result.get("overflow", {}).values()):
        raise ValueError("candidate overflow requires recovery; not a complete observation set")
    # IDs are stable under an input-list shuffle; they are observation IDs, not
    # any of the cube's physical point identities.
    points = sorted(perception_result["candidates"], key=lambda point: point["candidate_id"])
    names = [point["candidate_id"] for point in points]
    if len(names) != len(set(names)):
        raise ValueError("duplicate observation identifiers")
    result = []
    for index, point in enumerate(points):
        if point["frame_id"] != perception_result["frame_id"]:
            raise ValueError("mixed source frames")
        result.append(isotropic_candidate(candidate_id=index, xy_full_px=point["xy_full"],
            kind={"vertex": "corner", "center": "center"}[point["kind"]],
            sigma_reference_px=sigma_reference_px, detector_confidence=point["confidence_raw"],
            source="fresh_shared_heatmap", timestamp_s=perception_result["timestamp_s"]))
    return result
