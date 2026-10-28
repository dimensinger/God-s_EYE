"""为最终rank0轨迹定位残差到body贴片，保留方向歧义说明。"""
import json,pickle
from pathlib import Path
import numpy as np
from experiments.red_orange_ambiguity.run import orientations,mask,base
from core.temporal.beam_core.observation_alignment import _rotations,body_to_engine_permutation,_FACE_NORMALS,_FACE_COLORS
from core.temporal.beam_core.solver import scramble_to_s0
p=Path('output/img2251_test_20261022');e=p/'non_ro_area_experiment';r=json.loads((e/'additions_keep_original_on_conflict.json').read_text());colors={int(k):v for k,v in json.loads((e/'observations.json').read_text()).items()};conflict=json.loads((e/'summary.json').read_text())['rejected_center_layout_frames']
for f in conflict:colors[f]=pickle.load(open(p/f'run_1/f{f}_data.pkl','rb'))['colors_array']
state=scramble_to_s0(json.loads((p/'input.json').read_text())['scramble']);output={};ranked=[]
for t in r['candidates'][0]['trace']:
 f=t['frame'];raw=np.array(colors[f],np.uint8);targets=[];perms=[]
 for rot in _rotations():
  layout=_FACE_COLORS[np.argmax((rot@_FACE_NORMALS.T).T@_FACE_NORMALS.T,axis=1)]
  if mask(layout,raw[np.arange(4,54,9)]).any():continue
  perm=body_to_engine_permutation(rot);target=np.full(54,7,np.uint8);target[perm]=raw
  if not any(np.array_equal(target,x) for x in targets):targets.append(target);perms.append(perm)
 state=base.replay_moves(state,t['moves']);pick=t['orientation_candidate'];target=targets[pick];perm=perms[pick];bad=np.flatnonzero(mask(state,target));assert len(bad)==t['mismatches'];body=np.argsort(perm)[bad]
 old=pickle.load(open(p/f'run_1/f{f}_data.pkl','rb'))['colors_array'];added=[i for i,(a,b) in enumerate(zip(old,raw)) if a!=b]
 detail=dict(trace=t,body_colors=raw.tolist(),engine_target=target.tolist(),engine_state=state.tolist(),body_mismatch_indices=body.tolist(),added_indices=added,conflict_fallback=f in conflict,mismatch_details=[dict(body_index=int(i),observed=int(raw[i]),state_expected=int(state[perm[i]]),new_area_sample=int(i) in added) for i in body])
 output[f]=detail;ranked.append(dict(frame=f,mismatches=len(bad),gap=t['gap'],added=len(added),mismatching_added=sum(int(i) in added for i in body),moves=t['moves'],body_indices=body.tolist()))
assert state.tolist()==r['candidates'][0]['colors']
(e/'diagnostic_trace.json').write_text(json.dumps(output));(e/'residual_frames.json').write_text(json.dumps(ranked,indent=2));print('first',next(x for x in ranked if x['frame']>=195 and x['mismatches']>2))
