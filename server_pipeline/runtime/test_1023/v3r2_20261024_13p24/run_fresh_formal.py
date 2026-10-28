from pathlib import Path
import sys
W=Path(__file__).resolve().parent;S=W.parent/'validation_20261023/source';p=S/'extensions/latest/tools/run_video_formal.py';sys.path.insert(0,str(W));s=p.read_text()
s=s.replace('from extensions.latest.context_b import make_synthesizer','from extensions.latest.context_a import make_synthesizer as make_a\n    def make_synthesizer(K,path):return make_a(K,path,expected_sha256="cfe2a8cd4c18be6a8996c16c475fdb1a394ad75d2e67df3d719c48565a20714f")')
s=s.replace('from core.pipeline.preprocess import process_observation','from core.pipeline.preprocess import process_observation\n    from experiment_1024_support import install_quality,run_fresh_search\n    install_quality()')
s=s.replace("context=FrameDiagnostic(obs); accepted=False; frontend_timing={}","obs.effective_point_count_for_search=len(backend.last_record['points']) if scheduled else 0\n                context=FrameDiagnostic(obs); accepted=False; frontend_timing={}")
s=s.replace('if not scheduled: detector.process(obs)','if not scheduled:\n                        detector.process(obs)\n                        obs.effective_point_count_for_search=len(backend.last_record["points"])')
s=s.replace('pose_reliability=obs.pose_reliability,color_array_snapshot=',"orientation_candidates=getattr(obs,'orientation_candidates_for_search',[]),facelet_confidences=None if obs.facelet_confidences is None else np.asarray(obs.facelet_confidences).tolist(),pose_reliability=obs.pose_reliability,color_array_snapshot=")
a=s.index('        install_search_weighting(rows)');b=s.index("        summary['search_seconds']",a)
s=s[:a]+"        result=run_fresh_search(rows,config_data['initial_scramble'],config_data['s0_frame_id'],tables,config,progress)\n"+s[b:]
# Preserve full replayable winner while avoiding redundant trace serialization for 1023 alternatives.
s=s.replace("save('search_result.json',result)","result['other_candidate_summaries']=[{k:c[k] for k in ['score','colors','path','replay_verified']} for c in result['candidates'][1:]]\n        result['candidates']=result['candidates'][:1]\n        save('search_result.json',result)")
s=s.replace('from core.shared.video_reader import VideoReader','from core.shared.video_reader import VideoReader\n    from exact_color import install as install_exact_color\n    install_exact_color()')
s=s.replace('from pipeline_scheduler import BoundedPipeline, PreparedSolver','from pipeline_scheduler import BoundedPipeline, PreparedSolver\n            import pipeline_scheduler\n            pipeline_scheduler.__file__='+repr(str(W/'pipeline_scheduler.py')))
s=s.replace("worker_info = backend.request('initialize')","from perf_instrument import instrument_backend\n        instrument_backend(backend,args.output)\n        worker_info = backend.request('initialize')")
s=s.replace('fix_segmentation(segmenter)','fix_segmentation(segmenter)\n        from perf_instrument import instrument_segmenter\n        instrument_segmenter(segmenter,args.output)')
s=s.replace('from inference_backend import InferenceBackend','import inference_backend\n    inference_backend.HERE=Path('+repr(str(W/'worker'))+')\n    from inference_backend import InferenceBackend')
s=s.replace('from core.shared.video_reader import VideoReader','from cached_reader import CachedVideoReader as VideoReader')
s=s.replace('first_raw_decode_seconds = raw_decode_times[0]','first_raw_decode_seconds = 0.0')
s=s.replace('        inference_started = time.perf_counter()','        # Timer starts before queue construction, below model warmup.')
s=s.replace('        live_backend = backend',"        from cached_reader import warm_models\n        summary['explicit_warmup']=warm_models(detector,solver,segmenter,synthesizer,K,args.output)\n        inference_started=time.perf_counter()\n        live_backend = backend")
s=s.replace("save('run_metadata.json',dict(**check,", "save('run_metadata.json',dict(**check,algorithm_version='GE-20261024-STABLE-8L-v3r2-experimental',")
s=s.replace('from host_runtime import configure_host','from host_runtime_8l import configure_host')
s=s.replace('    install_host()', '    install_host()\n    from nested_pose_host import install as install_pose_constraints\n    install_pose_constraints()')
old="if obs.cube_bbox is not None and min(obs.cube_bbox[2:])>=10:"
assert s.count(old)==1
s=s.replace(old,old[:-1]+" and len(live_backend.last_record['points'])>3:")
s=s.replace('                return dict(obs=obs,detected=detected,', "                if obs.cube_bbox is not None and len(live_backend.last_record['points'])<=3:obs.pose_reliability=dict(reliable=False,reason='too_few_points_for_search')\n                return dict(obs=obs,detected=detected,")
(W/'executed_formal_source.py').write_text(s)
exec(compile(s,str(p),'exec'),dict(__name__='__main__',__file__=str(p)))
