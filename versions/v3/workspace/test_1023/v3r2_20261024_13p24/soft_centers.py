"""Global center-error tolerance; never accepts a state or a frame identifier."""
import numpy as np
from core.temporal.beam_core.observation_alignment import _rotations,_FACE_NORMALS,_FACE_COLORS,body_to_engine_permutation
_prepared=[(s,body_to_engine_permutation(s),_FACE_COLORS[np.argmax((s@_FACE_NORMALS.T).T@_FACE_NORMALS.T,axis=1)]) for s in _rotations()]
def orientation_candidates(colors):
 raw=np.asarray(colors,dtype=np.uint8);centers=raw[np.arange(4,54,9)];known=centers!=7
 if not np.any(known):return []
 out=[]
 for sigma,perm,layout in _prepared:
  mismatches=int(np.sum(layout[known]!=centers[known]));agreements=int(np.sum(known))-mismatches
  if mismatches>1 or agreements<1:continue
  target=np.full(54,7,dtype=np.uint8);target[perm]=raw
  out.append(dict(sigma=sigma.tolist(),target=target.tolist(),center_mismatches=mismatches))
 return out
