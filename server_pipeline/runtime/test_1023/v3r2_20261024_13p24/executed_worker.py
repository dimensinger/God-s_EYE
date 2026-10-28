"""Accepted Linux CPU pose worker; native assets are pinned and validated."""
import os
THREADS=int(os.environ.get('GODSEYE_THREADS','4'))
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]=str(THREADS)
import sys,json,time,contextlib,traceback,subprocess,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
TOOLS=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(TOOLS),str(ROOT)]


def serve():
    front=None;engine=None;adapter=None;diagnostics=None
    pool_controller=None;pool_module_count=-1
    config=json.loads(Path(os.environ['GODSEYE_NEW_PATHS_JSON']).read_text(encoding='utf-8'))
    from full_frozen_asset_guard108 import validate
    clean_asset_identity=validate(config)
    (Path(config['generated_output']).parent/'worker_full_frozen_asset_identity.json').write_text(json.dumps(clean_asset_identity,indent=2),encoding='utf-8')
    from host_runtime_8l import configure_host
    if config.get('layer_mode') not in ('clip','unwrapped') or config['layer_mode']!=os.environ.get('YYF_LAYER_MODE'):
        raise ValueError('Pose/color layer mode mismatch')
    query_policy=config.get('query_policy','none')
    if query_policy not in ('none','confidence50'):raise ValueError('Unknown explicit query policy')
    if query_policy!='none' and config.get('joint_seed_selection',False):raise ValueError('Confidence and joint policies cannot be combined')
    def diagnostic_request(observation,prediction):
        diagnostics.stdin.write(json.dumps(dict(command='evaluate',observation=observation,prediction=prediction))+'\n');diagnostics.stdin.flush()
        line=diagnostics.stdout.readline()
        if not line:raise RuntimeError('Old matching diagnostics worker exited')
        result=json.loads(line)
        if not result['ok']:raise RuntimeError(result['error'])
        return result['result']
    try:
        for line in sys.stdin:
            try:
                request=json.loads(line);command=request['command']
                if command=='close':break
                with contextlib.redirect_stdout(sys.stderr):
                    if front is None:
                        import numpy as np,cv2,openvino as ov,torch,numba,psutil,hashlib
                        from threadpoolctl import threadpool_limits
                        threadpool_limits(limits=THREADS);cv2.setNumThreads(THREADS);torch.set_num_threads(THREADS);torch.set_num_interop_threads(THREADS);numba.set_num_threads(THREADS)
                        affinity = configure_host(config, psutil.Process())
                        reference=TOOLS
                        sys.path.insert(0,str(reference))
                        import l192_runtime as F
                        from new_runtime import initialize,make_query
                        class Front:
                            def __init__(self):
                                core=ov.Core()
                                locator=Path(config['locator'])
                                keypoints=Path(config['keypoints'])
                                self.loc_model,self.loc=F.compile_graph(core,locator,THREADS)
                                self.point_model,self.point=F.compile_graph(core,keypoints,THREADS)
                                self.identity=dict(files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (locator,locator.with_suffix('.bin'),keypoints,keypoints.with_suffix('.bin'))},
                                    locator_input_shape=str(self.loc_model.input(0).partial_shape),keypoint_input_shape=str(self.point_model.input(0).partial_shape),
                                    actual_locator_input=[1,3,192,192],actual_keypoint_input=[1,3,320,320])
                            def detect(self,image,frame_key):
                                started=time.perf_counter();locator_audit=None
                                if config.get('locator_recovery'):
                                    from locator_recovery import detect_boxes
                                    boxes,scores,locator_audit=detect_boxes(self.loc,image)
                                else:
                                    started=time.perf_counter();tensor,transform=F.letterbox(image,192)
                                    self.loc.infer({0:tensor},share_inputs=True)
                                    outputs=[self.loc.get_output_tensor(i).data.copy() for i in range(3)]
                                    boxes,scores,_=F.decode_l192_locator(outputs,192,.45,.50)
                                    boxes=F.restore_boxes(boxes,transform,image.shape[:2])
                                order=np.argsort(-scores,kind='stable')[:16];boxes,scores=boxes[order],scores[order]
                                tm=dict(locator_ms=(time.perf_counter()-started)*1000)
                                record=dict(frame_key=frame_key,image_size=[image.shape[1],image.shape[0]],points=[],
                                    locator_box_xyxy=None,roi_xyxy=None,locator_confidence=None,all_cube_boxes=boxes.tolist())
                                record['locator_recovery']=locator_audit
                                live=dict(frame_id=int(frame_key),image_size=record['image_size'],rois=[])
                                if not len(boxes):return record,live,tm
                                # Same cube choice as prior video bridge: highest locator confidence.
                                low,high=F.square_roi(boxes[0]);side=int(high[0]-low[0])
                                if side<8:return record,live,tm
                                started=time.perf_counter();crop=F.crop_resize(image,low,high,320);tm['roi_ms']=(time.perf_counter()-started)*1000
                                started=time.perf_counter();tensor=np.ascontiguousarray(crop[:,:,::-1].transpose(2,0,1),np.float32)/255
                                pre=time.perf_counter();self.point.infer({0:tensor[None]},share_inputs=True);end=time.perf_counter()
                                a=np.asarray(self.point.get_output_tensor(0).data,np.float32)[0];b=np.asarray(self.point.get_output_tensor(1).data,np.float32)[0]
                                heat,offset=(a,b) if a.shape[0]==2 else (b,a)
                                for p in F.decode_point(heat,offset):
                                    record['points'].append(dict(kind=p['kind'],confidence=p['confidence'],xy_full=(low+np.asarray(p['xy_norm'])*side).tolist(),crop_side_x=float(side),crop_side_y=float(side),crop_id=0))
                                record['points']=F.deduplicate_points(record['points'],2.)
                                tm.update(point_tensor_preprocess_ms=(pre-started)*1000,point_infer_ms=(end-pre)*1000,point_postprocess_ms=(time.perf_counter()-end)*1000)
                                record.update(locator_box_xyxy=boxes[0].tolist(),roi_xyxy=np.r_[low,high].tolist(),locator_confidence=float(scores[0]))
                                live['rois']=[dict(low=low.tolist(),high=high.tolist(),points=record['points'])]
                                return record,live,tm
                        front=Front()
                        if 'private_assets' in config:raise RuntimeError('Targeted assets forbidden in full frozen baseline107')
                        if config.get('asset_scope')!='complete_frozen_original':raise RuntimeError('Explicit full frozen asset identity required')
                        engine,adapter,installation=initialize(config['source_root'],config['prior_runtime'],config['packed'],config['angular'],config['shared'],config['generated_output'],config['native_scanline'],config['dependency_patch'])
                        from full5_policy import build_from_existing_runtime
                        acceptance_extractor=build_from_existing_runtime()
                        if config.get('query_policy')!='confidence50':raise ValueError('L192 full5 test requires original confidence50 baseline')
                        if config.get('joint_seed_selection',False):
                            from joint_seed_selection import install
                            installation['joint_seed_selection']=install(engine,Path(config['generated_output']))
                        budget_audit=config.get('budget_audit',os.environ.get('YYF_BUDGET_AUDIT','profile'))
                        if budget_audit=='fast':from private_nn_budget_fast import NNBatchAudit
                        elif budget_audit=='profile':from private_nn_budget import NNBatchAudit
                        else:raise ValueError('Unknown budget audit method')
                        nn_audit=NNBatchAudit(engine)
                        nn_audit.failure_dir=Path(config['generated_output']).parent/'private_budget_failures'
                        module_sources=[]
                        for module_name,module_object in sorted(sys.modules.items()):
                            module_file=getattr(module_object,'__file__',None)
                            if not module_file:continue
                            module_path=Path(module_file).resolve()
                            if (module_path.is_relative_to(Path(config['source_root'])) or module_path.is_relative_to(Path(config['generated_output'])) or module_path.is_relative_to(ROOT) or module_path.is_relative_to(TOOLS.parent) or module_path.is_relative_to(TOOLS.parent/'angle')) and module_path.is_file():
                                module_sources.append(dict(module=module_name,path=str(module_path),sha256=hashlib.sha256(module_path.read_bytes()).hexdigest()))
                        installation['actual_loaded_module_files']=module_sources
                        installation['full_frozen_asset_identity']=clean_asset_identity
                        (Path(config['generated_output']).parent/'actual_loaded_module_files.json').write_text(json.dumps(module_sources,indent=2),encoding='utf-8')
                        diagnostics=subprocess.Popen([sys.executable,'-u','-S',os.environ['GODSEYE_OFFLINE_BOOTSTRAP'],str(TOOLS/'diagnostics_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=sys.stderr,text=True,encoding='utf-8',bufsize=1)
                    # Frozen imports reset environment limits; restore before cold JIT compilation.
                    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
                        os.environ[key]=str(THREADS)
                    # Reapply after third-party model initialization resets Torch to one.
                    limit_start=time.perf_counter()
                    if pool_controller is None or pool_module_count != len(sys.modules):
                        from threadpoolctl import ThreadpoolController
                        pool_controller=ThreadpoolController()
                        pool_module_count=len(sys.modules)
                    pool_controller.limit(limits=THREADS)
                    torch.set_num_threads(THREADS);numba.set_num_threads(THREADS);cv2.setNumThreads(THREADS)
                    thread_limit_seconds=time.perf_counter()-limit_start
                    if command=='initialize':
                        result=dict(initialized=True,frontend_threads=THREADS,numba_threads=numba.get_num_threads(),torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),cv_threads=cv2.getNumThreads(),threadpools=__import__('threadpoolctl').threadpool_info(),keypoint_threads=front.point_model.get_property('INFERENCE_NUM_THREADS'),
                            locator_threads=front.loc_model.get_property('INFERENCE_NUM_THREADS'),
                            frontend_identity=front.identity,
                            affinity=affinity,installation=installation,unverified_video_integration=False)
                    elif command=='saved_record':
                        from query_policy import select_query
                        from reassess_effective_observations import effective_record_from_mapping
                        raw_record=copy.deepcopy(request['record'])
                        _,selection=select_query(raw_record,query_policy)
                        effective_record,effective_policy=effective_record_from_mapping(raw_record,selection)
                        live=dict(frame_id=int(raw_record['frame_key']),image_size=raw_record['image_size'],
                            rois=[dict(low=raw_record['roi_xyxy'][:2],high=raw_record['roi_xyxy'][2:],points=copy.deepcopy(effective_record['points']))])
                        result=dict(record=effective_record,effective_record=effective_record,raw_record=raw_record,effective_observation_policy=effective_policy)
                    elif command=='detect':
                        image=np.load(request['image_npy'],mmap_mode='r',allow_pickle=False)
                        record,live,timing=front.detect(image,request.get('frame_key','0'))
                        from query_policy import select_query
                        from reassess_effective_observations import effective_record_from_mapping
                        raw_record=copy.deepcopy(record)
                        # Exactly one confidence decision. Applying its saved
                        # mapping below does not test confidence a second time.
                        selection_started=time.perf_counter()
                        _,selection=select_query(raw_record,query_policy)
                        effective_record,effective_policy=effective_record_from_mapping(raw_record,selection)
                        record=effective_record
                        if live['rois']:live['rois'][0]['points']=copy.deepcopy(effective_record['points'])
                        timing['effective_observation_selection_ms']=(time.perf_counter()-selection_started)*1000
                        result=dict(record=record,effective_record=effective_record,raw_record=raw_record,effective_observation_policy=effective_policy,timing=timing)
                    elif command=='pose':
                        started=time.perf_counter()
                        if str(live['frame_id'])!=request['record']['frame_key']:raise ValueError('Frame identity mismatch')
                        if request['record']!=effective_record:raise ValueError('Pose must consume the detect-stage effective record unchanged')
                        query=make_query(live,request['K'])
                        if query is None:raise ValueError('No ROI must be retained as empty upstream frame')
                        with nn_audit.observe():
                            adapter.reset();prediction=engine.infer(query)
                        network_budget=nn_audit.result(prediction)
                        engine_end=time.perf_counter()
                        model_choice_audit=None;original_pose_candidates=prediction['candidates']
                        if config.get('pose_model_selection',False):
                            from pose_model_selection import select as select_pose_model
                            roi=request['record']['roi_xyxy'];sigma_roi=config['pose_noise_native_px']*320/(roi[2]-roi[0])
                            prediction,model_choice_audit=select_pose_model(query,prediction,sigma_roi=sigma_roi)
                            prediction['candidates']=prediction['candidates'][:1]

                        from full5_policy import evaluate
                        acceptance_policy=evaluate(acceptance_extractor,query,prediction)
                        record=request['record'];grouped={'center':[],'vertex':[]}
                        for point in record['points']:
                            grouped[point['kind']].append({key:point[key] for key in ('xy_full','confidence','crop_side_x','crop_side_y')})
                        observation=dict(frame_key=record['frame_key'],coordinate_space='native_pixels',K=request['K'],image_size=record['image_size'],distortion_coefficients=[0.]*5,
                            observed_rois=[dict(roi=record['roi_xyxy'],box_xyxy=record['locator_box_xyxy'],points=grouped)])
                        adapted=diagnostic_request(observation,prediction)
                        from query_policy import map_prediction_to_raw
                        from reassess_effective_observations import native_observation
                        raw_prediction=map_prediction_to_raw(prediction,selection)
                        raw_audit_started=time.perf_counter()
                        raw_adapted=diagnostic_request(native_observation(raw_record,request['K']),raw_prediction) if selection['applied'] else adapted
                        raw_audit_seconds=time.perf_counter()-raw_audit_started
                        result=dict(record=record,prediction=adapted['prediction'],diagnostics=adapted['diagnostics'],original_viewport=adapted['original_viewport'],
                            pose_timing=dict(engine_ms=(engine_end-started)*1000,original_matching_diagnostics_ms=(time.perf_counter()-engine_end)*1000))
                        result['prediction']['full5_acceptance']=acceptance_policy
                        result['pose_model_selection']=model_choice_audit
                        result['original_pose_candidates']=original_pose_candidates
                        result['pose_timing']['model_selection_ms']=0. if model_choice_audit is None else model_choice_audit['seconds']*1000
                        result['pose_timing']['diagnostics_only_ms']=result['pose_timing']['original_matching_diagnostics_ms']-result['pose_timing']['model_selection_ms']
                        result['private_asset_budget']=network_budget
                        result.update(effective_record=effective_record,raw_record=raw_record,effective_observation_policy=effective_policy,
                            raw_result=raw_adapted,raw_engine_prediction=raw_prediction,raw_engine_prediction_selected=prediction,
                            native_diagnostic_observation_index_space='effective vertex-first order; map is effective_observation_policy.native_diagnostic_to_raw',
                            strict_observation_scopes=dict(effective='Original strict test on exactly the effective observations',raw='Separate original native diagnostics on all original raw observations; exclusions never imply raw all-point strict'),
                            raw_audit_seconds=raw_audit_seconds,budget_audit=budget_audit)
                        if config.get('joint_seed_selection',False):result['joint_seed_selection']=engine.last_joint_seed_selection
                    else:raise ValueError('Unsupported command')
                result['thread_limit_seconds']=thread_limit_seconds
                print(json.dumps(dict(ok=True,result=result),default=lambda v:v.tolist()),flush=True)
            except Exception:
                print(json.dumps(dict(ok=False,error=traceback.format_exc())),flush=True)
    finally:
        if diagnostics is not None:
            diagnostics.stdin.write('{"command":"close"}\n');diagnostics.stdin.flush();diagnostics.wait(timeout=15)


if __name__=='__main__':serve()
