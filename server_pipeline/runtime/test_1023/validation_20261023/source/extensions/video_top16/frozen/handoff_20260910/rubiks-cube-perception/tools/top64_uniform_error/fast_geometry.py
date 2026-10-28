from __future__ import annotations
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from core.metrics.facelet_geometry import build_facelet_geometry

INVALID_SCORE = 1e12

def _project(geometry,rvec,tvec,K):
 R=cv2.Rodrigues(np.asarray(rvec,float).reshape(3,1))[0];t=np.asarray(tvec,float).reshape(3)
 cam=geometry.corners_model.reshape(-1,3)@R.T+t
 if np.any(cam[:,2]<=1e-8):raise ValueError("geometry crosses camera plane")
 p=cam@np.asarray(K,float).T;p=(p[:,:2]/p[:,2:]).reshape(54,4,2)
 centers=geometry.centers_model@R.T+t;normals=geometry.normals_model@R.T
 facing=np.einsum("ij,ij->i",normals,centers)<0
 return p,p.mean(axis=1),facing

def _area(p):
 return abs(.5*np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))

def _bottleneck(cost):
 n,m=cost.shape
 if n==0:return 0.
 if m<n:return INVALID_SCORE
 values=np.unique(cost[np.isfinite(cost)])
 if not len(values):return INVALID_SCORE
 lo,hi=0,len(values)-1;answer=float("inf")
 while lo<=hi:
  mid=(lo+hi)//2; allowed=cost<=values[mid];rows,cols=linear_sum_assignment(~allowed)
  if bool(np.all(allowed[rows,cols])):answer=float(values[mid]);hi=mid-1
  else:lo=mid+1
 return answer

def score_candidates(scene,candidates):
 gtpoly,gtcenter,_=_project(scene.gt_geometry,scene.rvec_gt,scene.tvec_gt,scene.K)
 ids=[i for i in scene.gt_render.visible_physical_ids if scene.gt_render.regions_by_physical_id[i].view_angle_deg<80-1e-10]
 if not ids:return [],"NO_EVALUABLE_GT"
 gp=gtpoly[ids];gc=gtcenter[ids];scale=np.sqrt(np.maximum([_area(p) for p in gp],1.))
 rows=[]
 for candidate in candidates:
  try:
   g=build_facelet_geometry(active_axis=candidate.get("axis"),positive_layer_angle_deg=candidate.get("theta1_deg",0),negative_layer_angle_deg=candidate.get("theta2_deg",0))
   pp,pc,facing=_project(g,candidate["rvec"],candidate["tvec"],scene.K);pp=pp[facing];pc=pc[facing]
   center=np.linalg.norm(gc[:,None]-pc[None],axis=2)/scale[:,None];rr,cc=linear_sum_assignment(center)
   center_key=(float(center[rr,cc].max()) if len(rr)==len(ids) else INVALID_SCORE,float(center[rr,cc].mean()) if len(rr) else INVALID_SCORE)
   rows.append({"candidate_id":candidate["candidate_id"],"rank":candidate["rank"],"center_key":center_key,"polygons":pp})
  except Exception:rows.append({"candidate_id":candidate["candidate_id"],"rank":candidate["rank"],"center_key":(INVALID_SCORE,INVALID_SCORE),"polygons":np.empty((0,4,2))})
 for row in sorted(rows,key=lambda x:(x["center_key"],x["rank"]))[:8]:
  pp=row["polygons"];cost=np.full((len(gp),len(pp)),np.inf)
  for rev in (False,True):
   right=pp[:,::-1] if rev else pp
   for shift in range(4):
    d=np.linalg.norm(gp[:,None]-np.roll(right,shift,axis=1)[None],axis=-1).max(axis=-1)/scale[:,None]
    cost=np.minimum(cost,d)
  row["boundary_score"]=_bottleneck(cost)
 for row in rows:row.setdefault("boundary_score",INVALID_SCORE);row.pop("polygons")
 return rows,"OK"

def select_for_iou(scores,budget=4):
 if budget<=0:return []
 picked=[]
 def add(seq,n):
  for row in seq:
   if row["candidate_id"] not in picked:picked.append(row["candidate_id"])
   if len(picked)>=n:return
 add(sorted(scores,key=lambda x:(x["boundary_score"],x["center_key"],x["rank"])),min(2,budget))
 add(sorted(scores,key=lambda x:(x["center_key"],x["rank"])),min(3,budget))
 add(sorted(scores,key=lambda x:x["rank"]),budget)
 return picked[:budget]
