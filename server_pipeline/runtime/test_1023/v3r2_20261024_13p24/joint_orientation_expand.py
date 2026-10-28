"""Exact grouped expansion of (cube state, orientation) hypotheses."""
import numpy as np
from dataclasses import replace
def expand_joint(ns,original,beam,table,indices,config,weight):
 targets=ns._current_targets;groups={};pool={};evaluated=0;capacity=4*config.beam_width
 for i,candidate in enumerate(beam):
  previous_id=candidate.trace[-1]['orientation_id'] if candidate.trace else -1
  groups.setdefault(previous_id,[]).append(i)
 try:
  for previous_id,members in groups.items():
   for q,target in enumerate(targets):
    motion=0. if previous_id<0 else float(ns._orientation_motion[previous_id,q]);adjusted=[replace(beam[i],score=beam[i].score+motion) for i in members];ns._current_targets=[target]
    proposals,count=original(adjusted,table,indices,target,replace(config,beam_width=capacity,outlier_cost=config.outlier_cost*weight,mismatch_cost=config.mismatch_cost*weight));evaluated+=count
    for rank,colors,parent,row,mm,loss in proposals:
     parent=members[parent];newrank=(rank[0],rank[1],parent,row,q);key=(colors.tobytes(),int(ns._orientation_ids[q]));old=pool.get(key)
     if old is None or newrank<old[0]:pool[key]=(newrank,colors,parent,row,mm,loss+motion)
 finally:ns._current_targets=targets
 proposals=sorted(pool.values(),key=lambda p:p[0])[:capacity]
 if len(proposals)>config.beam_width:
  cutoff=proposals[config.beam_width-1][0][0]+config.mismatch_cost
  proposals=[p for i,p in enumerate(proposals) if i<config.beam_width or p[0][0]<=cutoff]
 return proposals,evaluated
