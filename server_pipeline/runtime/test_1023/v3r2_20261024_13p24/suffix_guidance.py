"""Observation-only proposal guidance along a previous inferred suffix.

No terminal state or solved criterion. Original cumulative score is unchanged.
The guiding suffix is an approximation, not an admissible search bound.
"""
import numpy as np
from core.temporal.beam_core import noise_tolerant_search as ns
def build(rows,reference,scramble,outlier_cost):
 byframe={r['frame_id']:r for r in rows};trace=reference['candidates'][0]['trace'];state=ns.scramble_to_s0(scramble);targets=[];weights=[]
 for q in trace:
  state=ns.replay_moves(state,q['moves']);r=byframe[q['frame']];alts=np.array([c['target'] for c in r['orientation_candidates']]);m=np.sum((alts!=7)&(alts!=state),axis=1);targets.append(alts[int(m.argmin())]);weights.append(min(1.,max(0.,(2*r['effective_observation_point_count']-(r.get('pose_reliability') or {}).get('model_parameters',8))/4)))
 costs=np.zeros((54,6));result={}
 for q,target,weight in zip(trace[::-1],targets[::-1],weights[::-1]):
  result[q['frame']]=costs.copy()
  costs+=outlier_cost*weight*((target[:,None]!=np.arange(6))&(target[:,None]!=7))
  perm=np.arange(54)
  for move in q['moves']:perm=perm[ns._BASIC_PERMS[move]]
  costs=costs[np.argsort(perm)]
 return result
