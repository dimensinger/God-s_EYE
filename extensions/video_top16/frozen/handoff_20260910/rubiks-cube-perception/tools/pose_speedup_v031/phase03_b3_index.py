"""Append 12288 new training templates to the already audited B2 index."""
import numpy as np
from tools.pose_speedup_v03.phase00 import lines
from tools.pose_speedup_v03.l0_retrieval import feature, primary
from .phase00 import RUN, TRAIN, VALID, observation_id, geometry_id, unique_check, digest
from .phase01 import check_scene,common_axis_state,write

OUT=RUN/"phase03/B3"
NEW=OUT/"new12288"
B2=RUN/"phase03/B2"
TUNE=RUN/"phase03/tune256"

def main():
    obs=list(lines(NEW/"observations.jsonl"));gt=list(lines(NEW/"hidden_gt.jsonl"))
    if len(obs)!=12288 or len(gt)!=12288 or [x["frame_key"] for x in obs]!=[x["frame_key"] for x in gt]:
        raise RuntimeError("B3 new dataset incomplete or misaligned")
    existing_obs=[];existing_gt=[]
    for folder in (TRAIN,VALID,B2/"new3072",TUNE):
        existing_obs.extend(lines(folder/"observations.jsonl"))
        existing_gt.extend(lines(folder/"hidden_gt.jsonl"))
    new_obs=unique_check(obs,"B3 observations",observation_id)
    new_gt=unique_check(gt,"B3 geometries",geometry_id)
    if new_obs & {observation_id(x) for x in existing_obs} or new_gt & {geometry_id(x) for x in existing_gt}:
        raise RuntimeError("B3 duplicates another data role")
    if {x["scene"]["seed"] for x in gt}!=set(range(2026104096,2026116384)):
        raise RuntimeError("B3 geometry seed range differs")
    checks=[check_scene(row["scene"],check_visibility=i<32) for i,row in enumerate(gt)]
    if max(x["projection_error_px"] for x in checks)>1e-6 or max(x["surface_quad_corner_error"] for x in checks)>1e-9:
        raise RuntimeError("B3 axis conversion failed")
    if any(x["visible_conflicts"] for x in checks[:32]):
        raise RuntimeError("B3 axis conversion changed self-visibility")
    old=np.load(B2/"index.npz",allow_pickle=False)
    f=[];q=[];boxes=[];cameras=[];keys=[]
    for record,truth in zip(obs,gt):
        value=feature(record)
        if value is None:raise RuntimeError("Missing B3 ROI")
        f.append(value);q.append(common_axis_state(truth["scene"])[0]);
        boxes.append(primary(record)["roi"]);cameras.append(record["K"])
        keys.append("B3:new12288:"+record["frame_key"])
    arrays=dict(features=np.vstack((old["features"],np.asarray(f,np.float32))),
                states=np.vstack((old["states"],np.asarray(q,np.float64))),
                boxes=np.vstack((old["boxes"],np.asarray(boxes,np.float64))),
                cameras=np.vstack((old["cameras"],np.asarray(cameras,np.float64))),
                keys=np.concatenate((old["keys"],np.asarray(keys))))
    if len(set(arrays["keys"].tolist()))!=16384 or any(not np.array_equal(arrays[k][:4096],old[k]) for k in old.files):
        raise RuntimeError("B3 index prefix or IDs incorrect")
    np.savez_compressed(OUT/"index.npz",**arrays)
    write(OUT/"index_contract.json",dict(rows=16384,parent_rows=4096,new_rows=12288,
          index_digest=digest(OUT/"index.npz"),new_observation_digest=digest(NEW/"observations.jsonl"),
          new_gt_digest=digest(NEW/"hidden_gt.jsonl"),new_error_lineage_digest=digest(NEW/"error_lineage.jsonl"),
          max_projection_error_px=max(x["projection_error_px"] for x in checks),
          max_surface_quad_corner_error=max(x["surface_quad_corner_error"] for x in checks),
          selected_visibility_conflicts=sum(x["visible_conflicts"] or 0 for x in checks[:32]),
          parent_prefix_exact=True,new_keys_namespaced=True,duplicate_observations=False,duplicate_geometries=False))

if __name__=="__main__":main()
