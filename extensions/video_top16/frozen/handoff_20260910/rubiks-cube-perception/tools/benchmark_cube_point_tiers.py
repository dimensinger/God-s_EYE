"""Measure a frozen CPU point candidate with primary and reserve outputs."""
import argparse
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import cv2
from tools import evaluate_cube_cascade as e
from tools import compare_cube_cascade_evaluations as c
from tools.evaluate_cube_points_openvino import decode
from core.perception.yolo_detector_cpu import YoloLetterboxTransform
from core.perception.point_confidence_tiers import partition_points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('export-manifest','reference','local-pack','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists()
    exp=json.loads(a.export_manifest.read_text());ref,frozen=c.read_evaluation(a.reference)
    assert exp['status']=='EXPORT_PARITY_PASS' and exp['source_checkpoint']['sha256']==ref['models']['points']['sha256']
    for kind in ('xml','bin'):
        assert e.sha256_file(Path(exp['openvino'][kind]))==exp['openvino'][kind+'_sha256']
    pack=json.loads((a.local_pack/'summary.json').read_text())
    assert pack['source_manifest_sha256']==ref['manifest']['sha256'] and pack['selected_count']==412
    records=[json.loads(x) for x in (a.local_pack/'evaluation_manifest.jsonl').read_text().splitlines()]
    assert len(records)==412 and {r['sample_id'] for r in records}==set(frozen)
    import openvino as ov
    cv2.setNumThreads(1);core=ov.Core()
    compiled=core.compile_model(exp['openvino']['xml'],'CPU',{'PERFORMANCE_HINT':'LATENCY','NUM_STREAMS':1,
                               'INFERENCE_NUM_THREADS':4,'INFERENCE_PRECISION_HINT':'f32'})
    assert compiled.get_property('INFERENCE_PRECISION_HINT')==ov.Type.f32 and list(compiled.get_property('EXECUTION_DEVICES'))==['CPU']
    request=compiled.create_infer_request()
    for _ in range(10):request.infer({0:np.zeros((1,3,256,256),np.float32)})
    contract={'schema':'cube-point-tiers-candidate-v1','model_sha256':ref['models']['points']['sha256'],
              'export_manifest':str(a.export_manifest.resolve()),'export_manifest_sha256':e.sha256_file(a.export_manifest),
              'thresholds':{'center_threshold':.45,'vertex_threshold':.40,'reserve_threshold':.25},
              'threshold_selection':'round4 existing-development grid; not independent calibration data',
              'comparison':'>','coordinate':'original_image_box_center','input_shape':[1,3,256,256],
              'confidence_semantics':'class_score_not_position_variance','pose_acceptance':'NOT_EVALUATED',
              'deployment':'CANDIDATE_ONLY','reserve_policy':'retain for future geometric consistency checks; no online GT or video-ID routing',
              'teacher_required_for_inference':False}
    a.output.mkdir(parents=True);e.write_json(a.output/'candidate_contract.json',contract)
    reader=e.ImageReader(a.local_pack);samples=[];per_roi=[];rows=[];primary_rows=[]
    try:
        with (a.output/'frames.jsonl').open('x',encoding='utf-8') as stream:
            for r in records:
                t0=time.perf_counter();frame=reader.read(r);t1=time.perf_counter();points=[];network=0.
                for roi in frozen[r['sample_id']]['predicted_rois']:
                    tr=YoloLetterboxTransform.create(frame.shape[:2],roi['roi_xyxy']);tensor=tr.prepare(frame)
                    stamp=time.perf_counter();request.infer({0:tensor},share_inputs=True)
                    raw=request.get_output_tensor(0).data.copy();elapsed=time.perf_counter()-stamp
                    network+=elapsed;per_roi.append(elapsed*1000)
                    decoded=decode(raw,tr,.25)
                    for point in decoded:point['crop_id']=roi['crop_id']
                    points.extend(decoded)
                merged=e.deduplicate_points(points,2.);t2=time.perf_counter()
                tiers=partition_points(merged,**contract['thresholds']);t3=time.perf_counter()
                assert len(tiers['primary'])+len(tiers['reserve'])==len(merged)
                sample={'read_hash_decode_ms':(t1-t0)*1000,'point_branch_decoded_frame_ms':(t3-t1)*1000,
                        'network_all_rois_ms':network*1000,'tier_split_ms':(t3-t2)*1000,
                        'total_encoded_frame_ms':(t3-t0)*1000}
                samples.append(sample)
                row={**frozen[r['sample_id']],'predicted_points':merged,'tiers':tiers,'timing_ms':sample,
                     'raw_point_prediction_count':len(points),
                     'cross_crop_duplicate_removed_count':len(points)-len(merged)}
                row['point_metrics']={k:e.match_points([p['xy_original_px'] for p in r['points'] if p['kind']==k],
                    [p['xy_full'] for p in merged if p['kind']==k]) for k in e.KINDS}
                primary={**row,'point_metrics':{k:e.match_points([p['xy_original_px'] for p in r['points'] if p['kind']==k],
                    [p['xy_full'] for p in tiers['primary'] if p['kind']==k]) for k in e.KINDS}}
                rows.append(row);primary_rows.append(primary)
                stream.write(json.dumps(row,allow_nan=False)+'\n')
    finally:reader.close()
    report={'status':'COMPLETED_CPU_CANDIDATE_DIAGNOSTIC','frames':412,'threads':4,'precision':'FP32',
            'primary_metrics':e.aggregate(primary_rows)['points'],
            'all_candidates_metrics':e.aggregate(rows)['points'],
            'primary_count':sum(len(r['tiers']['primary']) for r in rows),
            'reserve_count':sum(len(r['tiers']['reserve']) for r in rows),
            'timing_ms':{k:e.percentiles([s[k] for s in samples]) for k in samples[0]},
            'per_roi_network_ms':e.percentiles(per_roi),
            'frames_sha256':e.sha256_file(a.output/'frames.jsonl'),
            'includes':'original pixel crop, preprocess, network, NMS, deduplication and tier partition',
            'excludes':'locator, segmentation, pose solver and geometric reserve validation',
            'facelet_acceptance':'NOT_EVALUATED','deployment':'NONE'}
    e.write_json(a.output/'summary.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
