"""Validation only: actual legacy observation adapter versus existing candidates.

No training, threshold search, pose fusion, or production changes. The new
candidate uses the existing OpenVINO locator/points and existing PyTorch ROI
segmentation evaluation convention. This is a frontend test, not pose IoU.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'external/remote_godseye_v1/source'))
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'artifacts/precision_round7'))

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from v11_1.perception import UltralyticsPerception
from tools.precision_video_cascade import CascadePointsCPU
from tools import evaluate_cube_cascade as e


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def new_observe(frame, index, cascade, seg):
    cascade.detect(frame,index)
    details=cascade.last_details
    mask=np.zeros(frame.shape[:2],bool)
    mask_instances=0
    for roi in details['rois']:
        x0,y0,x1,y1=roi['roi_xyxy']
        crop=np.ascontiguousarray(frame[y0:y1,x0:x1])
        prediction=seg.predict(crop,imgsz=256,conf=.25,iou=.7,rect=False,
            retina_masks=True,device='cpu',verbose=False,max_det=300)[0]
        if prediction.masks is not None:
            masks=prediction.masks.data.cpu().numpy()
            if masks.shape[1:]!=crop.shape[:2]:raise ValueError('mask restore mismatch')
            mask[y0:y1,x0:x1]|=(masks>=.5).any(axis=0)
            mask_instances+=len(masks)
    return details,mask,mask_instances


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-images',type=int)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=ROOT/'external/evaluation_dev_full412/evaluation_manifest.jsonl'
    records=[json.loads(l) for l in manifest.read_text().splitlines()]
    if len(records)!=412 or len({r['sample_id'] for r in records})!=412:
        raise ValueError('expected complete unique development412')
    if args.max_images:records=records[:args.max_images]
    models={'old_points':ROOT/'external/remote_godseye_v1/models/cp_detect_v6.pt',
            'old_seg':ROOT/'external/remote_godseye_v1/models/seg_best_edition3.pt',
            'new_seg':ROOT/'artifacts/training/cube_cascade_v1/segmentation/best.pt'}
    source_paths=[Path(__file__), ROOT/'tools/precision_video_cascade.py',ROOT/'tools/evaluate_cube_cascade.py',
                  ROOT/'external/remote_godseye_v1/source/v11_1/perception.py',
                  ROOT/'external/remote_godseye_v1/source/v11_1/observation.py']
    protocol={'scope':'recognition frontend only; not full pose pipeline','manifest_sha256':sha(manifest),
        'sample_ids':[r['sample_id'] for r in records],'model_sha256':{k:sha(v) for k,v in models.items()},
        'source_sha256':{str(p):sha(p) for p in source_paths},'thresholds':'frozen existing: legacy .25; new center .45 vertex .40 reserve .25; seg .25',
        'legacy':'copied v11_1 UltralyticsPerception.observe; includes instance selection, point gating, conditional mask and mask semantics',
        'new':'existing CascadePointsCPU plus existing ROI segmentation inference convention; no LK on unordered stills; no pose integration',
        'new_seg_backend':'PyTorch CPU; this is not an OpenVINO segmentation speed claim',
        'timing':'decoded image to frontend output; alternate old/new order; GT scoring, IO, model load, warmup excluded',
        'warmup':10,'torch_threads':4,'opencv_threads':1,'batch':1,'hardware':platform.platform(),
        'gt':'human points and whole-cube visible mask; historical teacher exposure, not blind; no independent facelet IDs/pose GT',
        'no_optimization':True}
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    started=time.perf_counter()
    old=UltralyticsPerception(models['old_points'],models['old_seg'],device='cpu')
    cascade=CascadePointsCPU(4)
    seg=YOLO(str(models['new_seg']))
    if seg.names!={0:'cube'}:raise ValueError('unexpected segmentation class map')
    loaded=time.perf_counter()
    reader=e.ImageReader(manifest.parent)
    first=reader.read(records[0])
    for i in range(10):
        old.observe(first,i,i/30)
        new_observe(first,i,cascade,seg)
    # Ultralytics backend setup may reset CPU threads. Enforce the benchmark
    # setting after all predictors have been constructed and warmed.
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    startup={'model_load_ms':(loaded-started)*1000,'warmup_ms':(time.perf_counter()-loaded)*1000,
        'old_point_imgsz':old.keypoint_model.predictor.args.imgsz,'old_mask_imgsz':old.mask_model.predictor.args.imgsz,
        'old_mask_retina':old.mask_model.predictor.args.retina_masks,'new':cascade.provenance,
        'actual_torch_threads':torch.get_num_threads(),'actual_opencv_threads':cv2.getNumThreads(),
        'actual_torch_interop_threads':torch.get_num_interop_threads()}
    (args.output/'startup.json').write_text(json.dumps(startup,indent=2))
    all_rows={'legacy':[],'current_high':[],'current_all':[]}
    comparisons=[]
    try:
        with (args.output/'frames.jsonl').open('x') as stream:
            for index,r in enumerate(records):
                image=reader.read(r)
                times={}; outputs={}
                for mode in (('legacy','current') if index%2==0 else ('current','legacy')):
                    t=time.perf_counter()
                    outputs[mode]=old.observe(image,index,index/30) if mode=='legacy' else new_observe(image,index,cascade,seg)
                    times[mode]=(time.perf_counter()-t)*1000
                observation=outputs['legacy']
                old_points=[{'kind':kind,'xy_full':xy.tolist(),'confidence':float(c)}
                    for kind,coords,conf in [('vertex',observation.vertices_2d,observation.vertex_confidence),
                                             ('center',observation.centers_2d,observation.center_confidence)]
                    for xy,c in zip(coords,conf)]
                old_rois=[] if observation.cube_bbox is None else [{'xyxy':observation.cube_bbox.tolist()}]
                old_mask=observation.mask_raw
                if old_mask is None:old_mask=np.zeros(image.shape[:2],bool)
                details,new_mask,instances=outputs['current']
                masks={'legacy':old_mask,'current':new_mask}
                rows={'legacy':e.score_frame(r,old_rois,old_points,old_mask),
                      'current_high':e.score_frame(r,details['rois'],details['high_points'],new_mask),
                      'current_all':e.score_frame(r,details['rois'],details['high_points']+details['reserve_points'],new_mask)}
                rows['legacy']['actual_pose_eligible']=bool(observation.pose_eligible)
                rows['legacy']['mask_was_run']=observation.mask_raw is not None
                for name,row in rows.items():all_rows[name].append(row)
                delta={'sample_id':r['sample_id'],'video_id':r['video_id'],
                    'mask_iou_delta':rows['current_high']['mask_metrics']['iou']-rows['legacy']['mask_metrics']['iou'],
                    'correct5_delta_high':sum(rows['current_high']['point_metrics'][k]['correct_at_5px']-rows['legacy']['point_metrics'][k]['correct_at_5px'] for k in e.KINDS),
                    'correct5_delta_all':sum(rows['current_all']['point_metrics'][k]['correct_at_5px']-rows['legacy']['point_metrics'][k]['correct_at_5px'] for k in e.KINDS)}
                comparisons.append(delta)
                # Save actual masks losslessly for later inspection, outside timing.
                for name,mask in masks.items():
                    folder=args.output/'masks'/name
                    folder.mkdir(parents=True,exist_ok=True)
                    if not cv2.imwrite(str(folder/(r['sample_id']+'.png')),mask.astype(np.uint8)*255):raise OSError('mask write failed')
                stream.write(json.dumps({'sample_id':r['sample_id'],'video_id':r['video_id'],
                    'timing_ms':times,'rows':rows,'comparison':delta,'new_mask_instances':instances},allow_nan=False)+'\n')
                if (index+1)%25==0:print(json.dumps({'processed':index+1,'total':len(records)}),flush=True)
    finally:reader.close()
    for p,h in protocol['source_sha256'].items():
        if sha(p)!=h:raise ValueError('source changed during run')
    frame_rows=[json.loads(l) for l in (args.output/'frames.jsonl').read_text().splitlines()]
    report={'decision':'FRONTEND_VALIDATION_COMPLETE_POSE_NOT_EVALUATED','frames':len(records),
        'protocol_sha256':sha(args.output/'protocol.json'),'frames_sha256':sha(args.output/'frames.jsonl'),
        'metrics':{k:e.aggregate(v) for k,v in all_rows.items()},
        'by_video':{vid:{k:e.aggregate([r for r in v if r['video_id']==vid]) for k,v in all_rows.items()} for vid in sorted({r['video_id'] for r in records})},
        'latency_ms':{mode:e.percentiles([r['timing_ms'][mode] for r in frame_rows]) for mode in ('legacy','current')},
        'mask_regression_more_than_005':sum(r['mask_iou_delta']<-.05 for r in comparisons),
        'mask_improved_frames':sum(r['mask_iou_delta']>0 for r in comparisons),
        'mask_worsened_frames':sum(r['mask_iou_delta']<0 for r in comparisons),
        'point5_high_worse_frames':sum(r['correct5_delta_high']<0 for r in comparisons),
        'point5_all_worse_frames':sum(r['correct5_delta_all']<0 for r in comparisons),
        'worst_mask_regressions':sorted(comparisons,key=lambda x:x['mask_iou_delta'])[:10],
        'limitations':['development, historical teacher exposure','current segmentation is PyTorch CPU, locator/points OpenVINO','no sequence tracking on unordered stills','no pose/physical identity/facelet IoU','no complete new pipeline exists in this harness']}
    (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({'decision':report['decision'],'frames':len(records),'latency_ms':report['latency_ms']}),flush=True)


if __name__=='__main__':main()
