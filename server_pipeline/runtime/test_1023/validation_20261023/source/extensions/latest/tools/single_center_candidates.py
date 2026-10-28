"""Preserve all center-compatible orientations; never choose one arbitrarily."""
import numpy as np
from core.temporal.beam_core.observation_alignment import _rotations,_FACE_NORMALS,_FACE_COLORS,body_to_engine_permutation

def orientation_candidates(colors):
 raw=np.asarray(colors,dtype=np.uint8)
 if raw.shape!=(54,) or not np.all(np.isin(raw,[0,1,2,3,4,5,7])):raise ValueError('Invalid facelet colors')
 centers=raw[np.arange(4,54,9)];known=centers!=7
 if not np.any(known):return []
 candidates=[]
 for sigma in _rotations():
  physical_faces=np.argmax((sigma@_FACE_NORMALS.T).T@_FACE_NORMALS.T,axis=1)
  if not np.all(_FACE_COLORS[physical_faces][known]==centers[known]):continue
  permutation=body_to_engine_permutation(sigma);target=np.full(54,7,dtype=np.uint8);target[permutation]=raw
  assert sorted(target.tolist())==sorted(raw.tolist())
  candidates.append(dict(sigma=sigma.tolist(),target=target.tolist()))
 return candidates
