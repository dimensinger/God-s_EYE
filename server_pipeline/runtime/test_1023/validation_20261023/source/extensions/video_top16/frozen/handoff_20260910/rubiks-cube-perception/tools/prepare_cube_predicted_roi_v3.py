"""Append GT-free locator crops to TRAIN only; preserve the grouped validation set."""
from pathlib import Path
import argparse,json,os,sys,copy
from collections import Counter
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools import evaluate_cube_cascade as e
from tools.prepare_cube_points_aligned_dataset import (parse_labels,match_original_point_rows,transform_roi_labels,freeze_files,json_bytes,jsonl_bytes)

BASE_SHA='b0daae756207009d3244b53bd6ad28b095dfd6443eae45a9e5784ea6ddcfcf9f'
LOCATOR_SHA='698c6b66942d8a9d96f693307114f3c930e411036f72f890eeaa182616b38d37'

def make_labels(original_rows,original_indices,record,crop):
    h,w=record['image_height'],record['image_width'];x0,y0,x1,y1=crop
    indices=[i for i,p in enumerate(record['points']) if x0<=p['xy_original_px'][0]<x1 and y0<=p['xy_original_px'][1]<y1]
    # The affine helper independently verifies raw manual point identity. This
    # temporary center representation is only a cross-check, never a training box.
    lines=[]
    for i in indices:
        p=record['points'][i];x,y=p['xy_original_px'];cls={'center':0,'vertex':1}[p['kind']]
        lines.append(f'{cls} {(x-x0)/(x1-x0):.17g} {(y-y0)/(y1-y0):.17g} .01 .01\n')
    return transform_roi_labels(original_rows,original_indices,record['points'],indices,(h,w),crop,''.join(lines).encode())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','manifest','locator','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();base=a.base.resolve();out=a.output.resolve()
    if out.exists() or out.is_relative_to(base):raise ValueError('new independent output required')
    assert e.sha256_file(base/'dataset_manifest.json')==BASE_SHA and e.sha256_file(a.locator)==LOCATOR_SHA
    base_manifest=json.loads((base/'dataset_manifest.json').read_text());artifact=json.loads((base/'artifact_manifest.json').read_text())
    cache={}
    for item in artifact['files']:
        f=base/item['path'];s=f.stat();key=(s.st_dev,s.st_ino,s.st_size)
        if key not in cache:cache[key]=e.sha256_file(f)
        assert cache[key]==item['sha256'] and s.st_size==item['size_bytes']
    records=[json.loads(x) for x in a.manifest.read_text().splitlines()]
    assert e.sha256_file(a.manifest)==base_manifest['source_manifest_sha256']
    train=[r for r in records if r['split']=='train'];dev=[r for r in records if r['split']=='development']
    assert len(train)==2195 and len(dev)==412 and not {r['video_id'] for r in train}&{r['video_id'] for r in dev}
    source_labels={r['sample_id']:r for r in map(json.loads,(base/'source_original_label_manifest.jsonl').read_text().splitlines())}
    out.mkdir(parents=True);mutable={'dataset_manifest.json','artifact_manifest.json','points/train.txt'}
    for item in artifact['files']:
        rel=item['path'];source=base/rel;target=out/rel
        if rel in mutable:continue
        target.parent.mkdir(parents=True,exist_ok=True)
        if rel.endswith('.yaml') and '/' not in rel:
            target.write_text(source.read_text().replace(str(base),str(out)))
        elif rel.endswith('.txt') and ('/train.txt' in rel or '/development' in rel):
            target.write_text(source.read_text().replace(str(base),str(out)))
        else:os.link(source,target)
    oldlines=(base/'points/train.txt').read_text().splitlines()
    training_lines=[str(out/Path(x).relative_to(base)) for x in oldlines]
    from ultralytics import YOLO
    model=YOLO(str(a.locator));assert model.names=={0:'cube'}
    reader=e.ImageReader(a.manifest.parent);trace=[];counts=Counter()
    try:
        for number,r in enumerate(train):
            frame=reader.read(r)
            predictions=model.predict(frame,imgsz=320,rect=False,conf=.25,iou=.7,device='0',half=False,verbose=False,max_det=300)[0]
            rois=e.predicted_rois(e.result_boxes(predictions),frame.shape[:2],.25)
            info=source_labels[r['sample_id']];oldpath=Path(info['original_label']);assert e.sha256_file(oldpath)==info['label_sha256']
            original,old_indices,_=match_original_point_rows(parse_labels(oldpath.read_bytes(),{0,1,2}),r['points'],frame.shape[:2])
            counts['train_source_frames']+=1;counts['predicted_rois']+=len(rois)
            for roi in rois:
                crop=roi['roi_xyxy'];labels,details,points=make_labels(original,old_indices,r,crop)
                ambiguous=not points and any(min(crop[2],b['bbox_xyxy'][2])>max(crop[0],b['bbox_xyxy'][0]) and min(crop[3],b['bbox_xyxy'][3])>max(crop[1],b['bbox_xyxy'][1]) for b in r['cube_instances'])
                if ambiguous:
                    counts['ambiguous_zero_point_roi_excluded']+=1;continue
                stem=f"pred_{r['sample_id']}_{roi['crop_id']:02d}"
                ip=out/'points/images/train'/f'{stem}.png';lp=out/'points/labels/train'/f'{stem}.txt'
                assert not ip.exists() and not lp.exists()
                x0,y0,x1,y1=crop;assert cv2.imwrite(str(ip),frame[y0:y1,x0:x1]);lp.write_bytes(labels)
                training_lines.append(str(ip));counts['added_positive_rois' if points else 'added_negative_rois']+=1;counts['added_points']+=len(points)
                trace.append({'sample_id':r['sample_id'],'video_id':r['video_id'],'split':'train','source_image_sha256':r['image']['sha256'],'roi':roi,'image':ip.relative_to(out).as_posix(),'label':lp.relative_to(out).as_posix(),'manual_points':points,'box_clipped_count':sum(bool(d['clipped_edges']) for d in details)})
            if (number+1)%250==0:print(json.dumps({'processed':number+1,'counts':dict(counts)}),flush=True)
    finally:reader.close()
    assert len(training_lines)==len(set(training_lines))
    (out/'points/train.txt').write_text('\n'.join(training_lines)+'\n')
    (out/'predicted_training_rois.jsonl').write_bytes(jsonl_bytes(trace))
    manifest=copy.deepcopy(base_manifest)
    manifest['dataset_revision']='cube-predicted-roi-v3';manifest['stages']['points']['counts']['train']=len(training_lines)
    manifest['supervision_alignment']['method']='original_box_affine_to_frozen_train_locator_crop'
    manifest['supervision_alignment']['image_bytes_identical_to_v1']=False
    manifest['supervision_alignment']['sample_list_relative_paths_and_order_identical_to_v1']=False
    manifest['predicted_roi_training']={'locator_sha256':LOCATOR_SHA,'parent_dataset_sha256':BASE_SHA,'counts':dict(counts),'base_train_rois':len(oldlines),'total_train_rois':len(training_lines),'train_only':True,'validation_unchanged':True,'negative_policy':'zero manual points AND no overlap with any GT cube bbox','teacher_gt_used_for_crop_selection':False}
    (out/'dataset_manifest.json').write_bytes(json_bytes(manifest))
    (out/'artifact_manifest.json').write_bytes(json_bytes(freeze_files(out)))
    assert e.sha256_file(base/'dataset_manifest.json')==BASE_SHA
    print(json.dumps({'dataset_manifest_sha256':e.sha256_file(out/'dataset_manifest.json'),'artifact_manifest_sha256':e.sha256_file(out/'artifact_manifest.json'),'counts':dict(counts),'total_train_rois':len(training_lines),'output':str(out)}),flush=True)
if __name__=='__main__':main()
