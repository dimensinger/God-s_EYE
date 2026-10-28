import inspect,textwrap,time
import numpy as np

def install_quality():
 from core.pipeline import preprocess
 from soft_centers import orientation_candidates
 source=textwrap.dedent(inspect.getsource(preprocess.finish_observation))
 source=source.replace('known_centers < 2','known_centers < 1')
 source=source.replace('if find_correct_rotation_from_colors(obs.colors_array) is None:',"candidates=orientation_candidates(obs.colors_array)\n    obs.orientation_candidates_for_search=candidates\n    if not candidates or False:")
 source=source.replace("context.enter('save', diagnostics_dir)","if 2*obs.effective_point_count_for_search-(obs.pose_reliability or {}).get('model_parameters',8) < 2:\n        return reject('too_few_points_for_search')\n    context.enter('save', diagnostics_dir)")
 ns=dict(preprocess.__dict__);ns['orientation_candidates']=orientation_candidates;exec(compile(source,'<single-center-quality>','exec'),ns);preprocess.finish_observation=ns['finish_observation']

def run_fresh_search(rows,initial_scramble,s0_frame,tables,config,progress):
 from dataclasses import replace
 from core.temporal.beam_core import noise_tolerant_search as ns
 ns._current_targets=[]
 src=textwrap.dedent(inspect.getsource(ns._expand));old='projection = candidate.colors[table.states[chunk[:, None], visible]]\n            mismatches = np.count_nonzero(projection != target[visible], axis=1)'
 new='''mismatches = np.full(len(chunk), 55, dtype=np.int64)
            for alternative in _current_targets:
                alt_visible = np.flatnonzero(alternative != UNKNOWN)
                projection = candidate.colors[table.states[chunk[:, None], alt_visible]]
                mismatches = np.minimum(mismatches, np.count_nonzero(projection != alternative[alt_visible], axis=1))'''
 assert old in src;exec(compile(src.replace(old,new),'<multi-orientation-expand>','exec'),ns.__dict__)
 def chosen(rank):return ns._current_targets[rank[4]]
 ns._chosen_target=chosen
 src=textwrap.dedent(inspect.getsource(ns.search_observations));needle='moves = table.path(row)  # verifies the full 54-position permutation';assert needle in src;src=src.replace(needle,'target = _chosen_target(rank)\n            '+needle)
 src=src.replace('trace = dict(frame=frame, source=observation.source, from_frame=last_frame,','trace = dict(frame=frame, source=observation.source, orientation_id=int(_orientation_ids[rank[4]]), from_frame=last_frame,')
 from temporal_budget import depth_from_elapsed,SECONDS_PER_MOVE
 timestamps={r['frame_id']:float(r['timestamp_s']) for r in rows}
 ordered=sorted(timestamps)
 if any(not np.isfinite(timestamps[f]) for f in ordered) or any(timestamps[b]<=timestamps[a] for a,b in zip(ordered,ordered[1:])):raise ValueError('Invalid source timestamps')
 ns._frame_timestamps=timestamps;ns._depth_from_elapsed=depth_from_elapsed;ns._seconds_per_move=SECONDS_PER_MOVE
 old_depth='raw_depth = 0 if gap == 0 else int(gap // config.steps_per_move) + 1'
 assert old_depth in src
 src=src.replace(old_depth,'elapsed_seconds = _frame_timestamps[frame] - _frame_timestamps[last_frame]\n        raw_depth = _depth_from_elapsed(elapsed_seconds, _seconds_per_move)')
 src=src.replace('raw_depth_limit=raw_depth, depth_capped=raw_depth > depth)', 'raw_depth_limit=raw_depth, depth_capped=raw_depth > depth, elapsed_seconds=elapsed_seconds, seconds_per_move=_seconds_per_move)')
 src=src.replace('last_frame / config.fps','_frame_timestamps[last_frame]').replace('frame / config.fps','_frame_timestamps[frame]').replace('gap / config.fps','elapsed_seconds')
 src=src.replace('beam_saturated=len(beam) == config.beam_width,','beam_saturated=len(beam) == 4*config.beam_width, base_beam_width=config.beam_width, maximum_beam_width=4*config.beam_width, score_extension=config.mismatch_cost,')
 src=src.replace('mismatch_indices = np.flatnonzero((target != UNKNOWN) & (colors != target)).tolist()','mismatch_indices = np.flatnonzero((target != UNKNOWN) & (colors != target)).tolist()\n            assert len(mismatch_indices)==mismatches');exec(compile(src,'<multi-orientation-search>','exec'),ns.__dict__)
 from exact_search import install
 install(ns)
 from fast_small_expand import install as install_fast_small
 install_fast_small(ns)
 original=ns._expand;weight=[1.]
 def expand(beam,table,indices,target,cfg):
  from joint_orientation_expand import expand_joint
  return expand_joint(ns,original,beam,table,indices,cfg,weight[0])
 ns._expand=expand
 def observations():
  from soft_centers import _prepared
  lookup={tuple(s.flatten()):i for i,(s,perm,layout) in enumerate(_prepared)}
  previous=None;previous_time=None;previous_weight=None
  for r in rows:
   if not r['accepted'] or r['frame_id']<s0_frame:continue
   ns._current_targets=[np.array(c['target'],dtype=np.uint8) for c in r['orientation_candidates']];assert 1<=len(ns._current_targets)<=24
   weight[0]=min(1.,max(0.,(2*r['effective_observation_point_count']-(r.get('pose_reliability') or {}).get('model_parameters',8))/4))
   ns._orientation_ids=np.array([lookup[tuple(np.asarray(c['sigma']).flatten())] for c in r['orientation_candidates']])
   current=np.array([np.asarray(r['_camera_rotation'])@s.T for s,perm,layout in _prepared])
   if previous is None:ns._orientation_motion=np.zeros((24,len(ns._orientation_ids)))
   else:
    angles=np.arccos(np.clip((np.einsum('aij,bij->ab',previous,current[ns._orientation_ids])-1)/2,-1,1))
    ns._orientation_motion=np.log1p((angles/(r['_orientation_speed_scale']*(r['timestamp_s']-previous_time)))**2)*min(previous_weight,weight[0])*config.mismatch_cost
   yield ns.Observation(r['frame_id'],ns._current_targets[0],'fresh_full_pipeline')
   previous=current;previous_time=r['timestamp_s'];previous_weight=weight[0]
 return ns.search_observations(ns.scramble_to_s0(initial_scramble),s0_frame,observations(),tables=tables,config=config,progress_callback=progress)
