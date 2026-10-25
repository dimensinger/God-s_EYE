import os,sys,json,time,subprocess,hashlib
from pathlib import Path
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='8'
D=Path(__file__).resolve().parent;T=D.parent;B=T/'v3_20261024_13p24';R=T/'v3r2_20261024_13p24';S=T/'validation_20261023/source';TOOLS=S/'extensions/latest/tools';O=D/'pose_colors_heldout';O.mkdir(exist_ok=False)
sys.path[:0]=[str(R),str(S),str(TOOLS),str(S/'extensions/latest/angle/isolated_source')]
cfg=json.loads((B/'run_config.json').read_text())
os.environ.update(GODSEYE_CUBE_POLISH_LIBRARY=cfg['cube_polish'],GODSEYE_TOP16_ASSETS=cfg['top16_assets'])
os.environ.update(YYF_LAYER_MODE='unwrapped',YYF_OFFLINE_ENFORCE='1',YYF_OFFLINE_LOG=str(O/'offline.jsonl'),GODSEYE_OFFLINE_BOOTSTRAP=str(S/'extensions/latest/offline/bootstrap.py'),GODSEYE_NEW_PATHS_JSON=str(B/'run_config.json'),MPLCONFIGDIR=str(O/'mpl'),YOLO_CONFIG_DIR=str(O/'yolo'))
import numpy as np,cv2,torch
torch.set_num_threads(8);cv2.setNumThreads(8)
from core.pipeline.observation import FrameObservation
from core.pipeline.diagnostics import FrameDiagnostic,serializable
from core.module_a_detection.detector import apply_detection
from core.module_c_pose.pose_output import apply_pose
from experiment_1024_support import install_quality
install_quality()
from core.pipeline.preprocess import finish_observation
from extensions.latest.context_a import make_synthesizer
from robust_corrections import fix_colors
from angle_grid_contract_unwrapped import AngleGridSynthesizer
from reassess_effective_observations import native_observation
cam=json.loads((D/'rigid_calibration_profile.json').read_text());K=np.array(cam['K']);synth=AngleGridSynthesizer(fix_colors(make_synthesizer(K,T.parent/'color_training_20261023/delivery/color_A_four_videos_seed42.pt',expected_sha256='cfe2a8cd4c18be6a8996c16c475fdb1a394ad75d2e67df3d719c48565a20714f')))
meta=json.loads((R/'cache_manifest.json').read_text());cache=np.load(meta['path'],mmap_mode='r');base=[json.loads(x) for x in (D/'pose_colors_camera/rows.jsonl').read_text().splitlines()];previous_poses=[json.loads(x) for x in (D/'pose_colors_camera/poses.jsonl').read_text().splitlines()];changed=set(json.loads((D/'pose_refit_heldout/summary.json').read_text())['changed_frames'])
log=(O/'diagnostics_worker.log').open('w');worker=subprocess.Popen([str(T/'run_20261023/pose/bin/python'),'-u','-S',str(S/'extensions/latest/offline/bootstrap.py'),str(TOOLS/'diagnostics_worker.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
start=time.perf_counter();count=0;diagnostic_seconds=0.;color_seconds=0.;segmenter=None;segmentation_seconds=0.;additional_masks=0
try:
 with (O/'rows.jsonl').open('w') as out,(O/'poses.jsonl').open('w') as poses:
  for line in (D/'pose_refit_heldout/poses.jsonl').open():
   p=json.loads(line);fid=p['frame_id'];row=dict(base[fid]);row.update(accepted=False,failure_reason='original_segmentation_unavailable',orientation_candidates=[],color_array_snapshot=None,facelet_confidences=None);mask=B/'full_run/masks'/f'f{fid}.png'
   if not mask.exists():mask=D/'pose_colors_complete/masks'/f'f{fid}.png'
   if fid not in changed:
    row=base[fid];count+=bool(row['accepted']);out.write(json.dumps(row)+'\n');out.flush();poses.write(json.dumps(previous_poses[fid])+'\n');poses.flush();continue
   result=None;contract=None
   valid=p['selected_valid']
   if valid and not mask.exists() and len(p['record']['points'])>=4:
    if segmenter is None:
     from segmenter_unletterbox import YOLOCubeSegmenter
     from robust_corrections import fix_segmentation
     segmenter=YOLOCubeSegmenter(cfg['seg_model'],conf_threshold=.1,imgsz=1280,device='cpu');segmenter._model.to('cpu');segmenter._model.overrides['device']='cpu';fix_segmentation(segmenter)
    im=cache[fid].copy();segobs=FrameObservation(fid,im,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY));apply_detection(segobs,p['record']);tick=time.perf_counter();segmenter.process(segobs);segmentation_seconds+=time.perf_counter()-tick
    if segobs.cube_mask is None:
     x,y,w,h=segobs.cube_bbox;segobs.cube_mask=np.zeros(im.shape[:2],np.uint8);segobs.cube_mask[max(0,y):max(0,y+h),max(0,x):max(0,x+w)]=255
    mask=O/'masks'/f'f{fid}.png';mask.parent.mkdir(exist_ok=True);cv2.imwrite(str(mask),segobs.cube_mask);additional_masks+=1
   if mask.exists() and valid and p['prediction'] and p['prediction']['candidates']:
    tick=time.perf_counter();worker.stdin.write(json.dumps(dict(command='evaluate',observation=native_observation(p['record'],K.tolist()),prediction=p['prediction']))+'\n');worker.stdin.flush();response=json.loads(worker.stdout.readline());assert response['ok'],response;result=response['result'];diagnostic_seconds+=time.perf_counter()-tick
    im=cache[fid].copy();assert hashlib.sha256(im.tobytes()).hexdigest()==base[fid]['bgr_sha256'];obs=FrameObservation(fid,im,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY));apply_detection(obs,p['record']);apply_pose(obs,result);obs.unreliable_layers=set(result['unreliable_layers'] or []);active=result['prediction']['candidates'][0].get('model_selection',{}).get('active_layers',[6,7]);obs.unreliable_layers={name for index,name in enumerate(['U','D']) if name in obs.unreliable_layers and index+6 in active} if p['selected_valid'] else obs.unreliable_layers;obs.pose_reliability=dict(reliable=True,reason='',model_selection=p['selected_valid'],model_parameters=result['prediction']['candidates'][0].get('model_selection',{}).get('parameters',8));obs.effective_point_count_for_search=len(p['record']['points']);obs.cube_mask=cv2.imread(str(mask),0)
    context=FrameDiagnostic(obs);tick=time.perf_counter();accepted=finish_observation(context,synth,K,O,None);color_seconds+=time.perf_counter()-tick;contract=getattr(obs,'angle_grid_contract',None)
    row.update(accepted=accepted,failure_reason=context.reason,orientation_candidates=getattr(obs,'orientation_candidates_for_search',[]),color_array_snapshot=None if obs.colors_array is None else list(obs.colors_array),facelet_confidences=None if obs.facelet_confidences is None else obs.facelet_confidences.tolist(),pose_reliability=obs.pose_reliability,effective_unreliable_layers=sorted(obs.unreliable_layers),active_pose_layers=active)
    count+=accepted
    if fid in [0,30,133,219,925,961]:
     colors=np.asarray(obs.colors_array);conf=np.asarray(obs.facelet_confidences);mapping=(contract or {}).get('source_index_for_normalized_grid',list(range(54)));raw=colors.copy();raw[mapping]=colors;rawconf=conf.copy();rawconf[mapping]=conf;obs.colors_array=raw;obs.facelet_confidences=rawconf;context.emit(K,O/'diagnostics')
   out.write(json.dumps(serializable(row))+'\n');out.flush();poses.write(json.dumps(dict(frame_id=fid,result=result,angle_grid_contract=contract))+'\n');poses.flush()
   if fid%100==0:print(fid,'accepted',count,'elapsed',time.perf_counter()-start,flush=True)
finally:
 worker.stdin.write('{"command":"close"}\n');worker.stdin.flush();worker.wait(timeout=30);log.close()
(O/'summary.json').write_text(json.dumps(dict(accepted=count,seconds=time.perf_counter()-start,diagnostics_seconds=diagnostic_seconds,color_seconds=color_seconds,segmentation_seconds=segmentation_seconds,additional_masks=additional_masks,original_K=False,camera_source="rigid_calibration_profile",unchanged_frame_colors_reused=True,complete_available_masks=True,fixed_layer_uncertainty_propagated=True),indent=2));print('DONE',count,flush=True)
