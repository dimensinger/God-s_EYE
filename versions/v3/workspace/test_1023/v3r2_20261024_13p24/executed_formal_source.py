"""Accepted Linux CPU pipeline; portable paths and explicit video/search inputs."""
import argparse
import gc
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path
TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[2]
OLD = ROOT
sys.path.insert(0, str(TOOLS))


def main():
    process_started = time.perf_counter()
    assert os.environ.get('ORT_DISABLE_TELEMETRY')=='1', 'Process-lifetime official telemetry opt-out required'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cpu', type=int, default=0)
    parser.add_argument('--seg-imgsz',type=int,choices=[640,1280],default=1280)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--new-paths', required=True, type=Path)
    args = parser.parse_args()
    new_paths=json.loads(args.new_paths.read_text(encoding='utf-8'))
    assert new_paths.get('segmentation_deferred') is True and new_paths['segmentation_imgsz']==args.seg_imgsz
    assert new_paths.get('mask_coordinate_policy')=='unletterbox_centered_nearest'
    if new_paths.get('layer_mode') not in ('clip','unwrapped'):raise ValueError('Explicit valid layer mode required')
    os.environ['YYF_LAYER_MODE']=new_paths['layer_mode']
    from full_frozen_asset_guard108 import validate
    clean_asset_identity=validate(new_paths)
    from host_runtime_8l import configure_host
    for key in ('source_root','prior_runtime','packed','angular','shared','generated_output','native_scanline','dependency_patch'):
        if key not in new_paths:raise ValueError('Missing explicit new runtime path: '+key)
    os.environ['GODSEYE_NEW_PATHS_JSON']=str(args.new_paths.resolve())
    video = Path(new_paths['video'])
    assets = Path(new_paths['top16_assets'])
    seg_model = Path(new_paths['seg_model'])
    color_model = Path(new_paths['color_model'])
    table_dir = Path(new_paths['table_dir'])
    config_path = Path(new_paths['search_config'])
    native = Path(new_paths['cube_polish'])
    locator = Path(new_paths['locator'])
    keypoints = Path(new_paths['keypoints'])
    required = [video,seg_model,color_model,config_path,native,locator,locator.with_suffix('.bin'),keypoints,keypoints.with_suffix('.bin')]
    missing = [str(p) for p in required if not p.is_file()]
    if missing: raise FileNotFoundError(json.dumps(missing))
    manifest = json.loads(Path(new_paths['frame_manifest']).read_text()) if new_paths.get('frame_manifest') else None
    if manifest and hashlib.sha256(video.read_bytes()).hexdigest() != manifest['video_sha256']:
        raise ValueError('Video differs from supplied frame manifest')
    ids = [r['source_frame_id'] for r in manifest['frames']] if manifest else None
    threads=int(new_paths.get('threads',4))
    os.environ['GODSEYE_THREADS']=str(threads)
    os.environ['GODSEYE_COLOR_CONVERSION']=new_paths.get('color_conversion','reference')
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(threads)
    os.environ.update(GODSEYE_TOP16_ASSETS=str(assets.resolve()), GODSEYE_POSE_PYTHON=sys.executable,
                     GODSEYE_CUBE_POLISH_LIBRARY=str(native.resolve()), GODSEYE_OFFLINE_RUN='1',
                     YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false', PYTHONDONTWRITEBYTECODE='1',
                     PYTHONUTF8='1',
                     YOLO_CONFIG_DIR=str(Path(new_paths['cache_dir'])/'yolo'),
                     NUMBA_CACHE_DIR=str(Path(new_paths['cache_dir'])/'numba'))
    import psutil
    process = psutil.Process()
    affinity = configure_host(new_paths, process, bind=True)
    import cv2
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits, threadpool_info
    cv2.setNumThreads(threads); torch.set_num_threads(threads); torch.set_num_interop_threads(threads)
    limits = threadpool_limits(limits=threads)
    sys.path.insert(0, str(OLD))
    from dataclasses import fields
    import inference_backend
    inference_backend.HERE=Path('/mnt/d/Projects/other/GodsEye/test_1023/v3r2_20261024_13p24/worker')
    from inference_backend import InferenceBackend
    from cached_reader import CachedVideoReader as VideoReader
    from exact_color import install as install_exact_color
    install_exact_color()
    from core.shared.cube_model import camera_matrix
    from core.module_a_detection import KeypointDetector
    from segmenter_unletterbox import YOLOCubeSegmenter
    from deferred_segmentation import install_deferred
    from core.module_c_pose.top16_solver import Top16GeometrySolver
    from core.module_c_pose.reliability import assess_pose
    from full5_policy import install_host
    install_host()
    from nested_pose_host import install as install_pose_constraints
    install_pose_constraints()
    from core.module_d_state.cnn_synthesizer import CNNSynthesizer
    import core.module_d_state.cnn_runtime as color_runtime
    import core.module_d_state.cnn_synthesizer as color_synthesizer
    color_source = Path(color_runtime.__file__).read_text(encoding='utf-8')
    color_source = color_source.replace('import onnxruntime as ort', 'import onnxruntime as ort\n        ort.disable_telemetry_events()')
    for before, after in (('options.intra_op_num_threads = 4',f'options.intra_op_num_threads = {threads}'),
                          ('threads=4, checkpoint_sha256',f'threads={threads}, checkpoint_sha256')):
        if color_source.count(before) != 1: raise ValueError('Unexpected preserved color runtime source')
        color_source = color_source.replace(before,after,1)
    exec(compile(color_source,str(color_runtime.__file__),'exec'),color_runtime.__dict__)
    color_synthesizer.ColorCNNRuntime = color_runtime.ColorCNNRuntime
    from extensions.latest.context_a import make_synthesizer as make_a
    def make_synthesizer(K,path):return make_a(K,path,expected_sha256="cfe2a8cd4c18be6a8996c16c475fdb1a394ad75d2e67df3d719c48565a20714f")
    CNNSynthesizer = make_synthesizer
    from core.pipeline.observation import FrameObservation
    from core.pipeline.diagnostics import FrameDiagnostic, serializable
    from core.pipeline.preprocess import process_observation
    from experiment_1024_support import install_quality,run_fresh_search
    install_quality()
    from core.temporal.beam_core.noise_tolerant_search import NoiseSearchConfig, run_noise_tolerant_search, load_transition_tables
    if new_paths.get('experimental_color'):
        from extensions.latest.experimental_color import StatisticalSynthesizer,install_quality,run_ambiguous_search
        install_quality()
        strategy=new_paths['experimental_color']
        CNNSynthesizer=lambda K,path: StatisticalSynthesizer(K,path,strategy)
        run_noise_tolerant_search=run_ambiguous_search
    cv2.setNumThreads(threads); torch.set_num_threads(threads)
    check = dict(required_files=[str(p) for p in required], video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
                 frontend_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (locator,locator.with_suffix('.bin'),keypoints,keypoints.with_suffix('.bin'))},
                 source_frames=len(ids) if ids else None, afe=False, segmentation_deferred_after_full5=True, mask_coordinate_policy='unletterbox_centered_nearest', segmentation_imgsz=args.seg_imgsz, ORT_DISABLE_TELEMETRY=os.environ['ORT_DISABLE_TELEMETRY'], cpu_affinity=affinity, gc_enabled=gc.isenabled(),
                 cv_threads=cv2.getNumThreads(), torch_threads=torch.get_num_threads(),
                 torch_interop_threads=torch.get_num_interop_threads(), threadpools=threadpool_info(),
                 gpu_used=False, cpu_name=os.environ.get('PROCESSOR_IDENTIFIER'), python=sys.version)
    check['full_frozen_asset_identity']=clean_asset_identity
    if args.check_only:
        print(json.dumps(check, default=str)); return 0
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'full_frozen_asset_identity.json').write_text(json.dumps(clean_asset_identity,indent=2),encoding='utf-8')
    generated=Path(new_paths['generated_output']).resolve()
    if not generated.is_relative_to(args.output.resolve()):
        raise ValueError('Generated Python output must stay in this fresh video run directory')
    generated.mkdir(parents=True,exist_ok=False)
    def save(name, value):
        (args.output/name).write_text(json.dumps(serializable(value), indent=2, default=str)+'\n',encoding='utf-8')
    save('private_runtime_paths.json',new_paths)
    rows = []; accepted_ids = []; search_rows = []; reader = None; backend = None; scheduled = None; live_backend = None
    summary = dict(experimental_color=new_paths.get('experimental_color'),experimental_action_cost=new_paths.get('experimental_action_cost'),status='starting', version='full_frozen_assets_noafe_deferred_segmentation_fresh', checks=check,
                   prior_observation_reuse=False, candidate_selection='score_rank0', endpoint_evaluated=False,
                   query_policy=new_paths.get('query_policy','none'),joint_seed_selection=new_paths.get('joint_seed_selection',False),budget_audit=new_paths.get('budget_audit','profile'),effective_observation_selection_stage='detect_once',raw_complete_native_audit=True)
    summary['angle_grid_contract']=bool(new_paths.get('angle_grid_contract',False))
    try:
        load_started = time.perf_counter()
        import av
        original_av_open = av.open
        raw_decode_times = []
        class TimedContainer:
            def __init__(self, container): self.container = container
            def __getattr__(self, name): return getattr(self.container, name)
            def decode(self, *decode_args, **decode_kwargs):
                iterator = self.container.decode(*decode_args, **decode_kwargs)
                while True:
                    tick = time.perf_counter()
                    try: frame = next(iterator)
                    except StopIteration: return
                    raw_decode_times.append(time.perf_counter()-tick)
                    yield frame
        def single_thread_open(*open_args, **open_kwargs):
            container = original_av_open(*open_args, **open_kwargs)
            for video_stream in container.streams.video:
                video_stream.codec_context.thread_count = threads
            return TimedContainer(container)
        av.open = single_thread_open
        try:
            reader = VideoReader(str(video),color_conversion=new_paths.get('color_conversion','reference'))
        finally:
            av.open = original_av_open
        # Constructor decoded first raw frame; include it in initialization, not discarded.
        if reader._stream.codec_context.thread_count != threads: raise RuntimeError('Decoder threads not four')
        first_raw_decode_seconds = 0.0
        width, height = int(reader.get(3)), int(reader.get(4))
        K = np.asarray(new_paths['camera_K'], dtype=float)
        os.environ['GODSEYE_FRAME_SHAPE'] = json.dumps([height,width,3])
        backend = InferenceBackend(python_executable=new_paths['pose_python'])
        from perf_instrument import instrument_backend
        instrument_backend(backend,args.output)
        worker_info = backend.request('initialize')
        if worker_info['keypoint_threads'] != threads or worker_info['locator_threads'] != threads or worker_info['affinity'] != affinity:
            raise RuntimeError('Worker thread setting mismatch')
        detector = KeypointDetector(backend=backend); solver = Top16GeometrySolver(K, backend=backend)
        from ultralytics import utils as _yolo_utils
        from ultralytics.utils import torch_utils as _yolo_torch_utils
        _yolo_utils.NUM_THREADS=threads;_yolo_torch_utils.NUM_THREADS=threads
        segmenter = YOLOCubeSegmenter(str(seg_model), conf_threshold=.1, device='cpu', imgsz=args.seg_imgsz)
        # Original constructor ignores its device argument; explicitly fix its existing runtime option.
        segmenter._model.to('cpu'); segmenter._model.overrides['device']='cpu'
        from robust_corrections import fix_segmentation, fix_colors, install_search_weighting
        fix_segmentation(segmenter)
        from perf_instrument import instrument_segmenter
        instrument_segmenter(segmenter,args.output)
        process_observation=install_deferred(segmenter)
        def segmentation_shape_hook(module,inputs):
            segmenter._actual_tensor_shape=list(inputs[0].shape)
        segmenter._model.model.register_forward_pre_hook(segmentation_shape_hook)
        synthesizer = fix_colors(CNNSynthesizer(K, str(color_model)))
        if new_paths.get('angle_grid_contract',False):
            if new_paths.get('layer_mode')=='unwrapped':
                sys.path.insert(0,str(TOOLS.parent/'angle/isolated_source'))
                from angle_grid_contract_unwrapped import AngleGridSynthesizer
            else:
                from angle_grid_contract import AngleGridSynthesizer
            synthesizer=AngleGridSynthesizer(synthesizer)
        config_data = json.loads(config_path.read_text(encoding='utf-8'))
        config_data.update(initial_scramble=new_paths['scramble'],s0_frame_id=new_paths['s0_frame'])
        if new_paths.get('experimental_color'):config_data['action_cost']=float(new_paths.get('experimental_action_cost',1.))
        config_data['max_depth']=5
        config_data['fps']=float(reader._stream.average_rate)
        config = NoiseSearchConfig(**{k:v for k,v in config_data.items() if k in {f.name for f in fields(NoiseSearchConfig)}})
        tables = load_transition_tables(table_dir)
        summary['loading_seconds'] = time.perf_counter()-load_started
        save('camera.json',dict(K=K.tolist(), distortion_coefficients=[0.]*5, image_size=[width,height]))
        save('run_metadata.json',dict(**check,algorithm_version='GE-20261024-STABLE-8L-v3r2-experimental', worker=worker_info, search_config=config_data,
             image_size=[width,height], rotation=reader._rotation, hlg_conversion=reader.needs_conversion,
             decoder_threads=reader._stream.codec_context.thread_count,
             color_model=synthesizer.model_info, initial_first_decode_included_in_loading=True,
             first_raw_decode_seconds=first_raw_decode_seconds,
             first_decode_accounting='First raw decode is included in loading wall and attributed to frame0 decode; do not sum loading plus stage totals'))
        from cached_reader import warm_models
        summary['explicit_warmup']=warm_models(detector,solver,segmenter,synthesizer,K,args.output)
        inference_started=time.perf_counter()
        live_backend = backend
        if new_paths.get('execution','serial') == 'pipeline':
            from pipeline_scheduler import BoundedPipeline, PreparedSolver
            import pipeline_scheduler
            pipeline_scheduler.__file__='/mnt/d/Projects/other/GodsEye/test_1023/v3r2_20261024_13p24/pipeline_scheduler.py'
            from types import SimpleNamespace
            pose_solver=solver
            def prepare(packet,image,path):
                fid=packet['frame_id']
                obs=FrameObservation(fid,image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),source_frame_id=fid,source_timestamp_s=packet['timestamp'])
                live_backend.shared_frame_path=path
                tick=time.perf_counter();detector.process(obs);dtime=time.perf_counter()-tick
                detected=live_backend.last_result
                ptime=None;result=None
                if obs.cube_bbox is not None and min(obs.cube_bbox[2:])>=10 and len(live_backend.last_record['points'])>4:
                    tick=time.perf_counter();pose_solver.process(obs);ptime=time.perf_counter()-tick;result=pose_solver.last_result
                if obs.cube_bbox is not None and len(live_backend.last_record['points'])<=4:obs.pose_reliability=dict(reliable=False,reason='too_few_points_for_search')
                return dict(obs=obs,detected=detected,record=live_backend.last_record,pose_result=result,detector_time=dtime,pose_time=ptime)
            scheduled=BoundedPipeline(video,new_paths.get('queue_capacity',8),prepare)
            solver=PreparedSolver()
        # Timer starts before queue construction, below model warmup.
        with (args.output/'frame_timings.jsonl').open('x',encoding='utf-8') as timing_file, (args.output/'pose_results.jsonl').open('x',encoding='utf-8') as pose_file:
            fid = 0
            while True:
                started = time.perf_counter()
                packet=scheduled.next() if scheduled else None
                if scheduled:
                    ok=packet is not None;image=packet['obs'].image_bgr if ok else None
                    decode_seconds=packet['decode'] if ok else 0.
                    if ok:
                        if packet['frame_id']!=fid:raise RuntimeError('Pipeline frame order mismatch')
                        reader.last_pts=packet['pts'];reader.last_timestamp_s=packet['timestamp']
                        backend=SimpleNamespace(last_result=packet['detected'],last_record=packet['record'])
                        solver.last_result=packet['pose_result']
                else:
                    ok,image=reader.read();decode_seconds=time.perf_counter()-started
                if not ok:
                    summary['eof_decode_seconds'] = decode_seconds; break
                if fid == 0: decode_seconds += first_raw_decode_seconds
                choose_started=time.perf_counter()
                if manifest:
                    if fid >= len(ids): raise ValueError('Unexpected extra decoded frame')
                    expected=manifest['frames'][fid]
                    if reader.last_pts != expected['pts']: raise ValueError('Decoded PTS differs from common manifest')
                selection_seconds=time.perf_counter()-choose_started
                if image.shape[:2] != (height,width): raise ValueError('Display direction mismatch')
                if (args.output/'pause.request').exists(): raise InterruptedError('Pause requested')
                obs=packet['obs'] if scheduled else FrameObservation(fid,image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),source_frame_id=fid,source_timestamp_s=reader.last_timestamp_s)
                obs.effective_point_count_for_search=len(backend.last_record['points']) if scheduled else 0
                context=FrameDiagnostic(obs); accepted=False; frontend_timing={}
                try:
                    context.enter('A',None); tick=time.perf_counter()
                    if not scheduled:
                        detector.process(obs)
                        obs.effective_point_count_for_search=len(backend.last_record["points"])
                    context.timings['detector']=packet['detector_time'] if scheduled else time.perf_counter()-tick
                    frontend_timing=backend.last_result.get('timing',{}).copy()
                    frontend_raw_record=backend.last_result.get('raw_record',backend.last_record)
                    frontend_effective_policy=backend.last_result.get('effective_observation_policy')
                    if obs.cube_bbox is None or min(obs.cube_bbox[2:])<10:
                        context.status='rejected'; context.reason='no_cube_bbox_or_too_small'
                    else:
                        accepted=process_observation(context,solver,synthesizer,K,args.output,None)
                        if scheduled and packet['pose_time'] is not None:context.timings['pose']=packet['pose_time']
                except Exception as error:
                    context.exception(error); raise
                if new_paths.get('locator_recovery') and obs.cube_mask is not None:
                    mask_dir=args.output/'masks';mask_dir.mkdir(exist_ok=True)
                    cv2.imwrite(str(mask_dir/f'f{fid}.png'),obs.cube_mask)
                angle_contract=getattr(obs,'angle_grid_contract',None)
                if accepted:
                    accepted_ids.append(fid)
                    # Same extra PKL fields as run_private_postprocess, after
                    # unchanged raw CNN sampling and the shared contract wrapper.
                    if frontend_effective_policy is not None or angle_contract:
                        contract_write_started=time.perf_counter()
                        fp=args.output/f'f{fid}_data.pkl'
                        with fp.open('rb') as handle:data_saved=pickle.load(handle)
                        if frontend_effective_policy is not None:
                            data_saved['effective_observation_policy']=frontend_effective_policy
                            data_saved['raw_observation_point_count']=len(frontend_raw_record['points'])
                            data_saved['effective_observation_point_count']=len(backend.last_record['points'])
                        if angle_contract:data_saved['angle_grid_contract']=angle_contract
                        with fp.open('wb') as handle:pickle.dump(data_saved,handle)
                        context.timings['pkl_write']=context.timings.get('pkl_write',0.)+time.perf_counter()-contract_write_started
                pose_output=solver.last_result if 'pose' in context.timings else None
                raw_result=None if pose_output is None else pose_output.get('raw_result')
                raw_reliability_started=time.perf_counter()
                raw_reliability=None if raw_result is None else assess_pose(raw_result['prediction'],raw_result['diagnostics'])
                raw_reliability_seconds=time.perf_counter()-raw_reliability_started
                row=dict(frame_id=fid,source_frame_id=fid,pts=reader.last_pts,timestamp_s=reader.last_timestamp_s,
                    status=context.status,stop_stage=context.stage,failure_reason=context.reason,accepted=accepted,
                    decode=decode_seconds,frame_selection=selection_seconds,
                    locator=(frontend_timing.get('locator_ms',0.)+frontend_timing.get('locator_prepare_ms',0.))/1000,
                    roi=frontend_timing.get('roi_ms',0.)/1000,
                    keypoints=sum(frontend_timing.get(k,0.) for k in ('point_tensor_preprocess_ms','point_infer_ms','point_postprocess_ms'))/1000,
                    observation_selection=frontend_timing.get('effective_observation_selection_ms',0.)/1000,
                    raw_reliability_audit=raw_reliability_seconds,
                    angle_grid_contract=angle_contract,effective_observation_policy=frontend_effective_policy,
                    raw_observation_point_count=len(frontend_raw_record['points']),effective_observation_point_count=len(backend.last_record['points']),
                    frontend_details=frontend_timing,empty_locator=obs.cube_bbox is None,
                    empty_keypoints=sum(0 if a is None else len(a) for a in (obs.centers_2d,obs.corners_2d))==0,
                    pose_executed='pose' in context.timings,
                    empty_pose='pose' in context.timings and not bool(obs.pose_candidates), pose_candidates=len(obs.pose_candidates or []),
                    orientation_candidates=getattr(obs,'orientation_candidates_for_search',[]),facelet_confidences=None if obs.facelet_confidences is None else np.asarray(obs.facelet_confidences).tolist(),pose_reliability=obs.pose_reliability,color_array_snapshot=None if obs.colors_array is None else np.asarray(obs.colors_array).tolist(),segmentation_actual_tensor_shape=getattr(segmenter,'_actual_tensor_shape',None) if 'segmenter' in context.timings else None,segmentation_mask=None if obs.cube_mask is None else dict(shape=list(obs.cube_mask.shape),sha256=hashlib.sha256(obs.cube_mask.tobytes()).hexdigest(),nonzero=int(np.count_nonzero(obs.cube_mask))),**context.timings)
                row['bgr_sha256']=hashlib.sha256(image.tobytes()).hexdigest()
                row['frame_total']=time.perf_counter()-started
                if fid == 0: row['frame_total'] += first_raw_decode_seconds
                rows.append(row)
                timing_file.write(json.dumps(serializable(row))+'\n'); timing_file.flush()
                pose_file.write(json.dumps(serializable(dict(frame_id=fid,record=backend.last_record,effective_record=backend.last_record,raw_record=frontend_raw_record,effective_observation_policy=frontend_effective_policy,angle_grid_contract=angle_contract,prediction=pose_output,pose_reliability=obs.pose_reliability,raw_result=raw_result,raw_reliability=raw_reliability)))+'\n');pose_file.flush()
                if scheduled: scheduled.release(packet)
                fid+=1
                if fid%25==0: print(json.dumps(dict(frames=fid,accepted=len(accepted_ids))),flush=True)
        if ids is not None and fid != len(ids): raise ValueError(f'Expected {len(ids)} decoded frames, received {fid}')
        summary['video_inference_wall_seconds']=time.perf_counter()-inference_started
        (args.output/'frame_index.txt').write_text(','.join(map(str,accepted_ids)),encoding='utf-8')
        if not accepted_ids: raise RuntimeError('No accepted observations')
        def progress(row):
            search_rows.append(row)
            with (args.output/'search_frames.jsonl').open('a',encoding='utf-8') as handle: handle.write(json.dumps(serializable(row))+'\n')
        tick=time.perf_counter()
        result=run_fresh_search(rows,config_data['initial_scramble'],config_data['s0_frame_id'],tables,config,progress)
        summary['search_seconds']=time.perf_counter()-tick
        result['other_candidate_summaries']=[{k:c[k] for k in ['score','colors','path','replay_verified']} for c in result['candidates'][1:]]
        result['candidates']=result['candidates'][:1]
        save('search_result.json',result)
        (args.output/'rank0_moves.txt').write_text(' '.join(result['candidates'][0]['path'])+'\n',encoding='utf-8')
        summary.update(status='completed',source_frames=len(rows),selected_frames=len(rows),accepted_frames=len(accepted_ids))
    except BaseException:
        summary.update(status='failed',failure=traceback.format_exc());save('failure.json',summary);raise
    finally:
        def stats(values):
            a=np.asarray(values,float)
            return dict(count=len(a),total_seconds=float(a.sum()),p50_ms=float(np.percentile(a,50)*1000),p95_ms=float(np.percentile(a,95)*1000),p99_ms=float(np.percentile(a,99)*1000)) if len(a) else dict(count=0,total_seconds=0,p50_ms=None,p95_ms=None,p99_ms=None)
        # Missing stages contribute zero for each source frame; conditional counts also retained.
        summary['stages']={k:dict(stats([r.get(k,0.) for r in rows]),executed_count=sum(k in r for r in rows)) for k in
            ('decode','frame_selection','locator','roi','keypoints','observation_selection','raw_reliability_audit','detector','segmenter','pose','bitboard','quality','pkl_write','frame_total')}
        summary['stages']['search_per_accepted_observation']=stats([r['time'] for r in search_rows if 'time' in r])
        search_by_id={r['frame']:r['time'] for r in search_rows if 'time' in r and 'frame' in r}
        summary['stages']['search_per_source_frame']=stats([search_by_id.get(r['frame_id'],0.) for r in rows])
        summary['empty_outputs']={k:sum(bool(r[k]) for r in rows) for k in ('empty_locator','empty_keypoints','empty_pose')}
        summary['pose_not_executed']=sum(not r['pose_executed'] for r in rows)
        summary['actual_runtime_at_end']=dict(torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
            cv_threads=cv2.getNumThreads(),cpu_affinity=affinity,threadpools=threadpool_info())
        if 'segmenter' in locals():
            predictor=getattr(segmenter._model,'predictor',None)
            summary['actual_runtime_at_end']['segmentation_device']=str(getattr(predictor,'device','not_initialized'))
        if scheduled:
            summary['pipeline_queues']=scheduled.metrics
            scheduled.close()
        if live_backend is not None:backend=live_backend
        if reader: reader.release()
        if backend:
            backend._stderr.flush();backend._stderr.seek(0);(args.output/'worker.log').write_text(backend._stderr.read())
            backend.close()
        summary['gc_enabled_at_end']=gc.isenabled()
        summary['process_wall_seconds_before_summary_persistence']=time.perf_counter()-process_started
        save('timing_summary.json',summary)
        limits.restore_original_limits()
    return 0


if __name__=='__main__': raise SystemExit(main())

