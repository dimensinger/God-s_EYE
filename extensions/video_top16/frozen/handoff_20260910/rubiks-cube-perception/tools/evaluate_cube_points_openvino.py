"""Real412 point-only CPU evaluation on frozen predicted original-image crops."""
import argparse
from pathlib import Path
import sys,json,hashlib,copy,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import cv2
from tools import evaluate_cube_cascade as e
from tools import compare_cube_cascade_evaluations as c
from tools.evaluate_cube_points_alignment import emit_evaluation
from core.perception.yolo_detector_cpu import YoloLetterboxTransform,numpy_classwise_nms

def decode(raw,transform,confidence=.25):
    if raw.shape!=(1,6,5440) or not np.isfinite(raw).all():
        raise ValueError('expected finite two-class P2 output')
    a=raw[0].T; classes=a[:,4:].argmax(1); scores=a[np.arange(len(a)),4+classes]
    valid=scores>confidence; a=a[valid]; classes=classes[valid]; scores=scores[valid]
    boxes=np.concatenate((a[:,:2]-a[:,2:4]/2,a[:,:2]+a[:,2:4]/2),axis=1)
    keep,audit=numpy_classwise_nms(boxes,scores,classes,iou_threshold=.7,max_det=300)
    if audit['max_det_truncation_occurred']: raise ValueError('point output overflow')
    _,full=transform.restore_boxes(boxes[keep])
    centers=(full[:,:2]+full[:,2:])/2
    return [{'kind':('center','vertex')[int(classes[i])],'xy_full':xy.tolist(),'confidence':float(scores[i])} for i,xy in zip(keep,centers)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('export-manifest','local-pack','reference','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,2,4),default=4)
    a=p.parse_args(); assert not a.output.exists()
    exp=json.loads(a.export_manifest.read_text()); assert exp['status']=='EXPORT_PARITY_PASS'
    reference,by_id=c.read_evaluation(a.reference)
    assert exp['source_checkpoint']['sha256']==reference['models']['points']['sha256']
    pack=json.loads((a.local_pack/'summary.json').read_text()); assert pack['selected_count']==412
    assert pack['source_manifest_sha256']==reference['manifest']['sha256']
    records=[json.loads(x) for x in (a.local_pack/'evaluation_manifest.jsonl').read_text().splitlines()]
    assert len(records)==412 and {r['sample_id'] for r in records}==set(by_id)
    for k,pathk in (('xml_sha256','xml'),('bin_sha256','bin')):
        assert e.sha256_file(Path(exp['openvino'][pathk]))==exp['openvino'][k]
    import openvino as ov
    cv2.setNumThreads(1); core=ov.Core()
    compiled=core.compile_model(exp['openvino']['xml'],'CPU',{'PERFORMANCE_HINT':'LATENCY','NUM_STREAMS':1,'INFERENCE_NUM_THREADS':a.threads,'INFERENCE_PRECISION_HINT':'f32'})
    assert list(compiled.get_property('EXECUTION_DEVICES'))==['CPU'] and compiled.get_property('INFERENCE_PRECISION_HINT')==ov.Type.f32
    request=compiled.create_infer_request()
    for _ in range(10):request.infer({0:np.zeros((1,3,256,256),np.float32)})
    reader=e.ImageReader(a.local_pack); rows=[];times=[];net=[]
    try:
        for index,r in enumerate(records):
            start=time.perf_counter();frame=reader.read(r);decoded=time.perf_counter(); points=[];pre=0.;infer=0.;post=0.
            for roi in by_id[r['sample_id']]['predicted_rois']:
                t=time.perf_counter(); tr=YoloLetterboxTransform.create(frame.shape[:2],roi['roi_xyxy']);tensor=tr.prepare(frame);t1=time.perf_counter()
                request.infer({0:tensor},share_inputs=True);raw=request.get_output_tensor(0).data.copy();t2=time.perf_counter()
                preds=decode(raw,tr)
                for point in preds:point['crop_id']=roi['crop_id']
                points.extend(preds);t3=time.perf_counter()
                pre+=t1-t;infer+=t2-t1;post+=t3-t2;net.append((t2-t1)*1000)
            merged=e.deduplicate_points(points,2.); point_finished=time.perf_counter()
            row=copy.deepcopy(by_id[r['sample_id']]);row['predicted_points']=merged
            row['point_metrics']={k:e.match_points([v['xy_original_px'] for v in r['points'] if v['kind']==k],[v['xy_full'] for v in merged if v['kind']==k]) for k in e.KINDS}
            row.update(raw_point_prediction_count=len(points),cross_crop_duplicate_removed_count=len(points)-len(merged))
            row.pop('timing_ms',None)
            row['cpu_point_timing_ms']={'decode':(decoded-start)*1000,'preprocess':pre*1000,'network_all_rois':infer*1000,'postprocess':post*1000,'total_frame_point_branch':(point_finished-start)*1000}
            times.append(row['cpu_point_timing_ms']);rows.append(row)
            if (index+1)%100==0:print(json.dumps({'processed':index+1}),flush=True)
    finally:reader.close()
    a.output.mkdir(parents=True)
    profile=reference.get('frozen_evaluation',{}).get('profile','unspecified')
    emit_evaluation(a.output/'evaluation',rows,reference,reference['models']['points'],Path(reference['manifest']['path']),'cpu',profile,'OPENVINO_FP32',None)
    comparison=c.compare(a.output/'evaluation',a.reference)
    e.write_json(a.output/'vs_remote.json',comparison)
    report={'status':'COMPLETED_CPU_COMPONENT_EVALUATION','frames':412,'threads':a.threads,'device':'CPU','precision':'FP32','export_manifest_sha256':e.sha256_file(a.export_manifest),'metrics':e.aggregate(rows)['points'],'timings_ms':{k:e.percentiles([x[k] for x in times]) for k in times[0]},'per_roi_network_ms':e.percentiles(net),'warmup':10,'scope':'point branch including image decode, crop, preprocessing, all predicted ROIs and postprocess; locator and segmentation cached; no pose or full pipeline acceptance','facelet_acceptance':'NOT_EVALUATED_NO_INDEPENDENT_FACELET_GT'}
    e.write_json(a.output/'summary.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
