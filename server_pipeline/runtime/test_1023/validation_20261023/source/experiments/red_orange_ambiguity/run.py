"""离线红橙集合观测实验：缓存无CNN概率，保留{R,O}而非伪造概率。"""
import sys,json,time,types
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from core.temporal.beam_core import noise_tolerant_search as base
from core.temporal.beam_core.observation_alignment import _rotations,body_to_engine_permutation,_FACE_COLORS,_FACE_NORMALS
from core.temporal.beam_core.solver import scramble_to_s0
from core.temporal.engine.cube_state import CubeStateEngine

# 在独立模块中复用原搜索；仅替换观测评分与trace对应的方向，不改生产文件。
source=Path(base.__file__).read_text()
def replace(old,new):
 global source
 assert source.count(old)==1,old
 source=source.replace(old,new)
replace('target = _colors(observation.target, observation=True)','target = _colors(observation.target, observation=True)\n        global ACTIVE_TARGETS\n        ACTIVE_TARGETS = TARGETS[frame]')
replace('visible = np.flatnonzero(target != UNKNOWN)','visible = np.arange(54)')
replace('mismatches = np.count_nonzero(projection != target[visible], axis=1)','mismatches = ambiguity_counts(projection).min(axis=0)')
replace('mismatch_indices = np.flatnonzero((target != UNKNOWN) & (colors != target)).tolist()',"selected = int(ambiguity_counts(colors[None, :])[:, 0].argmin())\n            mismatch_indices = np.flatnonzero(ambiguity_mask(colors, ACTIVE_TARGETS[selected])).tolist()")
replace('quarter_turns=len(moves), known=known, mismatches=mismatches,','quarter_turns=len(moves), known=known, mismatches=mismatches,\n                         orientation_candidate=selected, orientation_candidates=len(ACTIVE_TARGETS),')
mod=types.ModuleType('core.temporal.beam_core.ro_experiment');mod.__package__='core.temporal.beam_core';sys.modules[mod.__name__]=mod
exec(compile(source,'<isolated ro search>','exec'),mod.__dict__)
def mask(colors,target):
 equal=(colors==target)|((colors>=4)&(colors<=5)&(target>=4)&(target<=5))
 return (target!=7)&~equal
mod.ambiguity_mask=mask
mod.ambiguity_counts=lambda projected:np.stack([np.count_nonzero(mask(projected,t),axis=1) for t in mod.ACTIVE_TARGETS])
def orientations(raw):
 raw=np.asarray(raw,np.uint8);centers=raw[np.arange(4,54,9)];result=[]
 for sigma in _rotations():
  layout=_FACE_COLORS[np.argmax((sigma@_FACE_NORMALS.T).T@_FACE_NORMALS.T,axis=1)]
  if np.any(mask(layout,centers)):continue
  target=np.full(54,7,np.uint8);target[body_to_engine_permutation(sigma)]=raw
  if not any(np.array_equal(target,t) for t in result):result.append(target)
 return result

def main():
 p=ROOT/'output/img2251_test_20261022';out=p/'red_orange_experiment';out.mkdir(exist_ok=False)
 (out/'isolated_search.py').write_text(source)
 rows=[json.loads(x) for x in (p/'run_1/frame_timings.jsonl').read_text().splitlines()]
 original=json.loads((p/'run_1/search_result.json').read_text());initial=scramble_to_s0(json.loads((p/'input.json').read_text())['scramble'])
 runtime=json.loads((p/'run_1/private_runtime_paths.json').read_text());tables=base.load_transition_tables(Path(runtime['table_dir']));solved=np.array(CubeStateEngine.solved().get_all_facelets())
 def metrics(r):
  c=r['candidates'][0];replayed=base.replay_moves(initial,c['path']);assert np.array_equal(replayed,c['colors'])
  early=[t for t in c['trace'] if t['frame']<195]
  return dict(raw_moves=len(c['path']),solved_facelets=int(sum(replayed==solved)),early_moves=sum(len(t['moves']) for t in early),early_observations=len(early),early_mismatches=sum(t['mismatches'] for t in early),score=c['score'],tracking=r['tracking_status'],replay_verified=True)
 report={'baseline':metrics(original),'note':'Set-valued R/O observations; no probabilities available in cache. No frame-195 constraint in search. Same depth/beam/action costs. Additional center-rejected frames are exploratory and did not pass original final geometry gate.'}
 for name,recover in [('accepted_only',False),('recover_center_rejections',True)]:
  targets={};audit=[]
  for row in rows:
   allowed=row['accepted'] or (recover and row['failure_reason'] in ('insufficient_known_centers','center_color_layout_invalid'))
   raw=row.get('color_array_snapshot')
   if not allowed or raw is None:continue
   opts=orientations(raw)
   if opts:targets[row['frame_id']]=opts
   audit.append(dict(frame_id=row['frame_id'],orientations=len(opts),known=sum(c!=7 for c in raw),accepted_originally=row['accepted']))
  mod.TARGETS=targets
  obs=[base.Observation(i,ts[0]) for i,ts in targets.items()]
  print(name,len(obs),'starting',flush=True);start=time.perf_counter()
  r=mod.search_observations(initial,0,obs,tables=tables,config=base.NoiseSearchConfig(**original['config']))
  def plain(x):return x.tolist() if hasattr(x,'tolist') else x.item()
  (out/f'{name}.json').write_text(json.dumps(r,default=plain));(out/f'{name}_observations.json').write_text(json.dumps(audit))
  report[name]=dict(metrics(r),seconds=time.perf_counter()-start,observations=len(obs),multiple_orientations=sum(len(x)>1 for x in targets.values()))
  (out/'summary.json').write_text(json.dumps(report,indent=2));print(report[name],flush=True)
if __name__=='__main__':main()
