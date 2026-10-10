"""Fix the B4 unmatched cost using only the separate tune256 split."""
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from tools.pose_speedup_v03.phase00 import lines
from .phase00 import RUN, digest, observation_id, geometry_id, TRAIN, VALID, unique_check
from .phase01 import write

TUNE=RUN/"phase03/tune256"
OUT=RUN/"phase03/B4"

def main():
    obs=list(lines(TUNE/"observations.jsonl"))
    truth=list(lines(TUNE/"hidden_gt.jsonl"))
    if len(obs)!=256 or len(truth)!=256 or [x["frame_key"] for x in obs]!=[x["frame_key"] for x in truth]:
        raise RuntimeError("Tune split incomplete or misaligned")
    new_train=RUN/"phase03/B2/new3072"
    old_obs={observation_id(x) for x in list(lines(TRAIN/"observations.jsonl"))+
             list(lines(VALID/"observations.jsonl"))+list(lines(new_train/"observations.jsonl"))}
    old_geom={geometry_id(x) for x in list(lines(TRAIN/"hidden_gt.jsonl"))+
              list(lines(VALID/"hidden_gt.jsonl"))+list(lines(new_train/"hidden_gt.jsonl"))}
    unique_check(obs,"tune observations",observation_id)
    unique_check(truth,"tune geometries",geometry_id)
    if any(observation_id(x) in old_obs for x in obs) or any(geometry_id(x) in old_geom for x in truth):
        raise RuntimeError("Tune split duplicates old data")
    residual=[]
    for record,gt in zip(obs,truth):
        if len(record["observed_rois"])!=1:continue
        box=record["observed_rois"][0]
        x1,y1,x2,y2=box["roi"]
        scale=np.asarray([max(x2-x1,1.),max(y2-y1,1.)])
        scene=gt["scene"]
        for kind,coords,mask in (("vertex","corners_xy","visible_corners"),
                                 ("center","centers_xy","visible_centers")):
            observed=np.asarray([p["xy_full"] for p in box["points"].get(kind,[])],float).reshape(-1,2)
            true=np.asarray(scene[coords],float)[np.asarray(scene[mask],bool)].reshape(-1,2)
            if not len(observed) or not len(true):continue
            d=np.linalg.norm(observed[:,None]-true[None,:],axis=2)
            rr,cc=linear_sum_assignment(d)
            for i,j in zip(rr,cc):
                if d[i,j]<=20.:
                    residual.append(float(np.linalg.norm((observed[i]-true[j])/scale)))
    if len(residual)<500:raise RuntimeError("Too few tune residuals")
    p95=float(np.percentile(residual,95))
    penalty=float(np.clip(3*p95,.02,.15))
    write(OUT/"unmatched_penalty.json",dict(value=penalty,formula="clip(3 * tune P95 normalized matched residual, 0.02, 0.15)",
          matched_points=len(residual),p95_normalized_residual=p95,
          tune_geometry_seed=2026300000,tune_error_seed=2026301000,
          tune_observation_digest=digest(TUNE/"observations.jsonl"),
          tune_gt_digest=digest(TUNE/"hidden_gt.jsonl"),
          development_or_holdout_used=False))

if __name__=="__main__":main()
