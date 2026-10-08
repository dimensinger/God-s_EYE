"""CPU candidate caching and video-group confidence calibration on real412.

Development diagnostics only: these videos already participated in checkpoint
selection. The leave-video-out analysis isolates threshold fitting, not training.
"""
from pathlib import Path
import argparse
import json
import sys
import itertools
import gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from tools import evaluate_cube_cascade as e
from tools import compare_cube_cascade_evaluations as c
from tools.evaluate_cube_points_openvino import decode
from tools.train_cube_points_alignment import match_counts
from core.perception.yolo_detector_cpu import YoloLetterboxTransform

GRID=[.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,.55,.60]
KINDS=('center','vertex')

def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def score(counts):
    gt,pred,tp2,tp5=map(int,counts)
    return {'gt':gt,'predictions':pred,'tp2':tp2,'tp5':tp5,
            'fn5':gt-tp5,'fp5':pred-tp5,'pck2':tp2/gt if gt else 0.,
            'pck5':tp5/gt if gt else 0.,'precision5':tp5/pred if pred else 0.,
            'f1_5':2*tp5/(gt+pred) if gt+pred else 0.}

def select(table,indices):
    """Choose two class thresholds using only explicitly supplied video rows."""
    sums=table[np.asarray(indices,dtype=int)].sum(axis=0)
    candidates=[]
    for i,j in itertools.product(range(len(GRID)),repeat=2):
        m=score(sums[0,i]+sums[1,j])
        key=(m['f1_5'],m['pck5'],m['pck2'],-m['fp5'],
             -abs(GRID[i]-.25)-abs(GRID[j]-.25))
        candidates.append((key,i,j,m))
    _,i,j,m=max(candidates)
    return (i,j),m

def selected_counts(table,indices,choice):
    subset=table[np.asarray(indices,dtype=int)]
    return (subset[:,0,choice[0]]+subset[:,1,choice[1]]).sum(axis=0)

def cache(config,out):
    import openvino as ov
    import cv2
    cv2.setNumThreads(1)
    out.mkdir(parents=True,exist_ok=False)
    pack=Path(config['local_pack'])
    records=[json.loads(x) for x in (pack/'evaluation_manifest.jsonl').read_text().splitlines()]
    pack_audit=json.loads((pack/'summary.json').read_text())
    assert len(records)==pack_audit['selected_count']==412
    bindings={}
    for name,spec in config['models'].items():
        ref,rows=c.read_evaluation(Path(spec['reference']))
        exp=json.loads(Path(spec['export_manifest']).read_text())
        assert exp['status']=='EXPORT_PARITY_PASS'
        assert exp['source_checkpoint']['sha256']==ref['models']['points']['sha256']
        assert pack_audit['source_manifest_sha256']==ref['manifest']['sha256']
        assert {r['sample_id'] for r in records}==set(rows)
        for kind in ('xml','bin'):
            assert e.sha256_file(Path(exp['openvino'][kind]))==exp['openvino'][kind+'_sha256']
        bindings[name]={'model_sha256':ref['models']['points']['sha256'],
                        'export_manifest_sha256':e.sha256_file(Path(spec['export_manifest'])),
                        'reference_frames_sha256':ref['frames_sha256']}
    write(out/'plan.json',{'config':config,'bindings':bindings,'grid':GRID,'cache_confidence':.01,
                          'timing_scope':'NOT_A_BENCHMARK','independent_blind_test':False})
    reader=e.ImageReader(pack);core=ov.Core()
    try:
        for name,spec in config['models'].items():
            exp=json.loads(Path(spec['export_manifest']).read_text())
            ref,frozen=c.read_evaluation(Path(spec['reference']))
            compiled=core.compile_model(exp['openvino']['xml'],'CPU',{
                'PERFORMANCE_HINT':'LATENCY','NUM_STREAMS':1,'INFERENCE_NUM_THREADS':4,
                'INFERENCE_PRECISION_HINT':'f32'})
            assert compiled.get_property('INFERENCE_PRECISION_HINT')==ov.Type.f32
            assert list(compiled.get_property('EXECUTION_DEVICES'))==['CPU']
            request=compiled.create_infer_request()
            with (out/(name+'.jsonl')).open('x',encoding='utf-8') as f:
                for i,r in enumerate(records):
                    image=reader.read(r);points=[]
                    for roi in frozen[r['sample_id']]['predicted_rois']:
                        transform=YoloLetterboxTransform.create(image.shape[:2],roi['roi_xyxy'])
                        request.infer({0:transform.prepare(image)},share_inputs=True)
                        raw=request.get_output_tensor(0).data.copy()
                        low=decode(raw,transform,.01)
                        # Verify cache filtering equals normal NMS at the frozen operating point.
                        normal=decode(raw,transform,.25)
                        assert [p for p in low if p['confidence']>.25]==normal
                        for p in low:p['crop_id']=roi['crop_id']
                        points.extend(low)
                    merged=e.deduplicate_points(points,2.)
                    row={'sample_id':r['sample_id'],'video_id':r['video_id'],
                         'points':merged,'manual_points':r['points']}
                    f.write(json.dumps(row,allow_nan=False)+'\n')
                    if (i+1)%100==0:print(json.dumps({'model':name,'frames':i+1}),flush=True)
            del request,compiled
            gc.collect()
    finally:reader.close()
    write(out/'cache_manifest.json',{'status':'COMPLETED','files':[
        {'path':name+'.jsonl','sha256':e.sha256_file(out/(name+'.jsonl'))} for name in config['models']]})

def analyze(out):
    plan=json.loads((out/'plan.json').read_text())
    inventory=json.loads((out/'cache_manifest.json').read_text())
    assert inventory['status']=='COMPLETED' and plan['grid']==GRID
    tables={};reports={};ids=None;videos=None
    for entry in inventory['files']:
        path=out/entry['path'];assert e.sha256_file(path)==entry['sha256']
        name=path.stem
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        current=[(r['sample_id'],r['video_id']) for r in rows]
        if ids is None:ids=current;videos=sorted({v for _,v in ids})
        assert current==ids and len(rows)==412 and len(videos)==3
        table=np.zeros((len(rows),2,len(GRID),4),dtype=np.int64)
        for i,r in enumerate(rows):
            for k,kind in enumerate(KINDS):
                gt=[p['xy_original_px'] for p in r['manual_points'] if p['kind']==kind]
                for j,threshold in enumerate(GRID):
                    pred=[p['xy_full'] for p in r['points'] if p['kind']==kind and p['confidence']>threshold]
                    a=match_counts(gt,[k]*len(gt),pred,[k]*len(pred),2.)
                    b=match_counts(gt,[k]*len(gt),pred,[k]*len(pred),5.)
                    table[i,k,j]=len(gt),len(pred),a['tp'],b['tp']
        tables[name]=table
        full=list(range(len(rows)));fixed=(GRID.index(.25),)*2
        choice,m=select(table,full)
        held_counts=np.zeros(4,dtype=np.int64);folds=[]
        for video in videos:
            train=[i for i,(_,v) in enumerate(ids) if v!=video]
            hold=[i for i,(_,v) in enumerate(ids) if v==video]
            assert set(train).isdisjoint(hold)
            selected,train_m=select(table,train)
            counts=selected_counts(table,hold,selected);held_counts+=counts
            folds.append({'held_video':video,'fit_videos':[v for v in videos if v!=video],
                          'fit_frames':len(train),'held_frames':len(hold),
                          'thresholds':{k:GRID[j] for k,j in zip(KINDS,selected)},
                          'fit_metrics':train_m,'held_metrics':score(counts),
                          'held_fixed025':score(selected_counts(table,hold,fixed))})
        reports[name]={'fixed025':score(selected_counts(table,full,fixed)),
                       'same_development_best':{'thresholds':{k:GRID[j] for k,j in zip(KINDS,choice)},'metrics':m},
                       'threshold_crossfit':score(held_counts),'folds':folds}
        np.save(out/(name+'_threshold_counts.npy'),table)
    # Model choice also excludes the held video. Checkpoint training/selection remains exposed.
    nested=[];total=np.zeros(4,dtype=np.int64)
    for video in videos:
        train=[i for i,(_,v) in enumerate(ids) if v!=video]
        hold=[i for i,(_,v) in enumerate(ids) if v==video]
        options=[]
        for name,table in tables.items():
            choice,m=select(table,train)
            options.append(((m['f1_5'],m['pck5'],m['pck2'],-m['fp5']),name,choice))
        _,name,choice=max(options)
        counts=selected_counts(tables[name],hold,choice);total+=counts
        nested.append({'held_video':video,'selected_model':name,
                       'thresholds':{k:GRID[j] for k,j in zip(KINDS,choice)},'held_metrics':score(counts)})
    report={'status':'COMPLETED_DEVELOPMENT_CALIBRATION','grid':GRID,'models':reports,
            'model_and_threshold_crossfit':{'metrics':score(total),'folds':nested},
            'scope':'only threshold/model-choice fitting excludes held video; existing training/checkpoint selection used development videos',
            'independent_blind_test':False,'facelet_acceptance':'NOT_EVALUATED','deployment':'NONE'}
    write(out/'calibration_report.json',report)
    print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('cache','analyze'))
    p.add_argument('--config',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='cache':cache(json.loads(a.config.read_text()),a.output)
    else:analyze(a.output)
