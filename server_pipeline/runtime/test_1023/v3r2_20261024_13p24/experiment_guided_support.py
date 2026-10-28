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
 def chosen(colors):return ns._target_by_state[colors.tobytes()]
 ns._chosen_target=chosen
 src=textwrap.dedent(inspect.getsource(ns.search_observations));needle='moves = table.path(row)  # verifies the full 54-position permutation';assert needle in src;src=src.replace(needle,'target = _chosen_target(colors)\n            '+needle)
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
 original=ns._expand;weight=[1.];current_frame=[None]
 def expand(beam,table,indices,target,cfg):
  # Keep near-tied alternatives within one ordinary color mismatch of the base beam cutoff.
  # No solved-state criterion, historical trajectory, frame ID or video-specific value is used.
  proposals,evaluated=original(beam,table,indices,target,replace(cfg,beam_width=8*cfg.beam_width,outlier_cost=cfg.outlier_cost*weight[0],mismatch_cost=cfg.mismatch_cost*weight[0]))
  future=ns._future_costs[current_frame[0]]
  ranked=sorted(((p[0][0]+float(future[np.arange(54),p[1]].sum()),p) for p in proposals),key=lambda item:(item[0],item[1][0]))
  cutoff=ranked[min(cfg.beam_width,len(ranked))-1][0]+cfg.mismatch_cost
  proposals=[p for i,(score,p) in enumerate(ranked[:4*cfg.beam_width]) if i<cfg.beam_width or score<=cutoff]
  proposals.sort(key=lambda p:p[0])
  # Same first-minimum orientation as the former per-candidate Python loop.
  states=np.stack([p[1] for p in proposals]);targets=np.stack(ns._current_targets)
  counts=np.count_nonzero((states[:,None,:]!=targets[None,:,:])&(targets[None,:,:]!=7),axis=2)
  choices=np.argmin(counts,axis=1)
  ns._target_by_state={p[1].tobytes():ns._current_targets[int(i)] for p,i in zip(proposals,choices)}
  return proposals,evaluated
 ns._expand=expand
 def observations():
  for r in rows:
   if not r['accepted'] or r['frame_id']<s0_frame:continue
   current_frame[0]=r['frame_id']
   ns._current_targets=[np.array(c['target'],dtype=np.uint8) for c in r['orientation_candidates']];assert 1<=len(ns._current_targets)<=24
   weight[0]=min(1.,max(0.,(2*r['effective_observation_point_count']-(r.get('pose_reliability') or {}).get('model_parameters',8))/4))
   yield ns.Observation(r['frame_id'],ns._current_targets[0],'fresh_full_pipeline')
 return ns.search_observations(ns.scramble_to_s0(initial_scramble),s0_frame,observations(),tables=tables,config=config,progress_callback=progress)
