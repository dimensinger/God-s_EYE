"""Exact rank and distinct-state selection for <=32 transitions per parent."""
import numpy as np
def install(ns):
 original=ns._expand
 def expand(beam,table,rows,target,config):
  if len(rows)>32:return original(beam,table,rows,target,config)
  rows=np.asarray(rows);B=len(beam);R=len(rows)
  states=np.ascontiguousarray(np.stack([c.colors for c in beam])[:,table.states[rows]].reshape(-1,54))
  mm=np.full(len(states),55,dtype=np.int64)
  for alt in ns._current_targets:
   visible=np.flatnonzero(alt!=ns.UNKNOWN);mm=np.minimum(mm,np.count_nonzero(states[:,visible]!=alt[visible],axis=1))
  losses=ns.observation_loss(mm,config);parents=np.repeat(np.arange(B),R);ids=np.tile(rows,B)
  turns=np.repeat([len(c.path) for c in beam],R)+table.quarter_turns[ids]
  scores=np.repeat([c.score for c in beam],R)+losses+config.action_cost*table.quarter_turns[ids]
  order=np.lexsort((ids,parents,turns,scores))
  keys=np.ascontiguousarray(states[order]).view(np.dtype((np.void,54))).reshape(-1)
  first=np.unique(keys,return_index=True)[1];chosen=order[np.sort(first)[:config.beam_width]]
  proposals=[((float(scores[j]),int(turns[j]),int(parents[j]),int(ids[j])),states[j].copy(),int(parents[j]),int(ids[j]),int(mm[j]),float(losses[j])) for j in chosen]
  return proposals,B*R
 ns._expand=expand
