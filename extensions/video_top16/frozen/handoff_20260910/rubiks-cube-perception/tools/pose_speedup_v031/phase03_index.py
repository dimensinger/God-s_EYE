"""Build B2 by extending A0 with new, independently checked training geometries."""
from __future__ import annotations

import json

import numpy as np

from tools.pose_speedup_v03.phase00 import lines
from tools.pose_speedup_v03.l0_retrieval import feature, primary
from .phase00 import RUN, TRAIN, VALID, observation_id, geometry_id, digest, unique_check
from .phase01 import OUT as A0, common_axis_state, check_scene, write

OUT = RUN / "phase03/B2"
NEW = OUT / "new3072"


def main():
    observations = list(lines(NEW / "observations.jsonl"))
    truths = list(lines(NEW / "hidden_gt.jsonl"))
    if len(observations) != 3072 or len(truths) != 3072:
        raise RuntimeError("New training batch incomplete")
    if [x["frame_key"] for x in observations] != [x["frame_key"] for x in truths]:
        raise RuntimeError("New training observation/GT row mismatch")
    prior_obs = list(lines(TRAIN / "observations.jsonl"))
    prior_gt = list(lines(TRAIN / "hidden_gt.jsonl"))
    valid_obs = list(lines(VALID / "observations.jsonl"))
    valid_gt = list(lines(VALID / "hidden_gt.jsonl"))
    new_obs = unique_check(observations, "new training observations", observation_id)
    new_geom = unique_check(truths, "new training geometries", geometry_id)
    if (new_obs & {observation_id(x) for x in prior_obs+valid_obs} or
        new_geom & {geometry_id(x) for x in prior_gt+valid_gt}):
        raise RuntimeError("New training observation or geometry duplicates old training/validation")
    seed_set = {x["scene"]["seed"] for x in truths}
    if seed_set != set(range(2026101024, 2026104096)):
        raise RuntimeError("Unexpected B2 geometry seeds")
    checks = [check_scene(row["scene"], check_visibility=i<32) for i,row in enumerate(truths)]
    if max(x["projection_error_px"] for x in checks) > 1e-6 or max(x["surface_quad_corner_error"] for x in checks) > 1e-9:
        raise RuntimeError("New training axis conversion failed")
    if any(x["visible_conflicts"] for x in checks[:32]):
        raise RuntimeError("New training axis conversion changed self visibility")
    original = np.load(A0 / "index.npz", allow_pickle=False)
    new_features = []
    new_states = []
    new_boxes = []
    new_cameras = []
    new_keys = []
    for obs,truth in zip(observations, truths):
        f = feature(obs)
        if f is None:
            raise RuntimeError("New training observation has no ROI")
        q,_ = common_axis_state(truth["scene"])
        new_features.append(f)
        new_states.append(q)
        new_boxes.append(primary(obs)["roi"])
        new_cameras.append(obs["K"])
        new_keys.append("B2:new3072:"+obs["frame_key"])
    arrays = dict(features=np.vstack([original["features"], np.asarray(new_features,np.float32)]),
                  states=np.vstack([original["states"], np.asarray(new_states,np.float64)]),
                  boxes=np.vstack([original["boxes"], np.asarray(new_boxes,np.float64)]),
                  cameras=np.vstack([original["cameras"], np.asarray(new_cameras,np.float64)]),
                  keys=np.concatenate([original["keys"], np.asarray(new_keys)]))
    if len(set(arrays["keys"].tolist())) != 4096:
        raise RuntimeError("B2 template IDs not unique")
    if any(not np.array_equal(arrays[name][:1024],original[name]) for name in original.files):
        raise RuntimeError("Original A0 prefix changed")
    np.savez_compressed(OUT / "index.npz",**arrays)
    report = dict(rows=4096, old_rows=1024, new_rows=3072,
                  index_digest=digest(OUT / "index.npz"), new_source_digests={
                      name:digest(NEW / name) for name in
                      ("observations.jsonl","hidden_gt.jsonl","error_lineage.jsonl","config.json")},
                  max_projection_error_px=max(x["projection_error_px"] for x in checks),
                  max_surface_quad_corner_error=max(x["surface_quad_corner_error"] for x in checks),
                  selected_visibility_conflicts=sum(x["visible_conflicts"] or 0 for x in checks),
                  exact_observation_overlap=False, exact_geometry_overlap=False,
                  original_prefix_exact=True, new_keys_namespaced=True)
    write(OUT / "index_contract.json",report)


if __name__ == "__main__":main()
