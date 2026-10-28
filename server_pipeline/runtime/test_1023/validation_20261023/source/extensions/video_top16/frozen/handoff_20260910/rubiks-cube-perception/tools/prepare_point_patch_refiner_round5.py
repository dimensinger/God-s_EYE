"""Freeze real detector errors and manual supervision for the round-5 patch head."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import cv2
import numpy as np
import evaluate_cube_cascade as ec
from training.point_patch_refiner.patches import CROP_CONTRACT, extract_patch_rgb, patch_crosses_image_border

MODEL_SHA = "b400e33ef8ddf1d1f9316d3ada85d57f77d88bd5691982698155fe723f0ff940"
SOURCE_SHA = "f514a8712da7d8294d0b273fbcf9896f1580c2037f5d160787ad9c847d118edb"
TRAIN_ROIS_SHA = "1ed610ece3e136879f43ef6fb3e5bfcf10c6862dc6adfbfeacb0c42b4676327d"
DEV_FRAMES_SHA = "d6c454c34ef213e87104d3c99fa99dd259f0eae3f61abf06068a4dc2438260d7"

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]

def validate_roi_sources(records, train_rows, dev_rows, *, expected_development_count=412):
    """Join immutable locator coordinates to original images without using GT geometry.

    The TRAIN trace is already filtered by the earlier training-data producer:
    three zero-point, GT-overlapping crops were omitted. This influences training
    sampling; it is not an online GT route and is not the complete raw locator output.
    """
    source = {r['sample_id']: r for r in records}
    if len(source) != len(records):
        raise ValueError('duplicate source sample IDs')
    if any(r['split'] not in ('train','development') or r.get('video_id') in (None,'') for r in records):
        raise ValueError('source split and video identity required')
    groups = {split:{str(r['video_id']) for r in records if r['split']==split}
              for split in ('train','development')}
    hashes = {split:{r['image']['sha256'] for r in records if r['split']==split}
              for split in ('train','development')}
    if groups['train'] & groups['development'] or hashes['train'] & hashes['development']:
        raise ValueError('video or encoded-image split leakage')
    dev_ids = {sid for sid,r in source.items() if r['split']=='development'}
    if len(dev_ids) != expected_development_count:
        raise ValueError('unexpected development source count')
    rois, seen_dev, seen_crop = defaultdict(list), set(), set()

    def append_roi(sid, roi):
        record = source[sid]
        w,h = record['image_width'],record['image_height']
        crop_id = roi.get('crop_id')
        crop = roi.get('roi_xyxy')
        if isinstance(crop_id,bool) or not isinstance(crop_id,int) or crop_id < 0:
            raise ValueError('nonnegative integer crop_id required')
        if (sid,crop_id) in seen_crop:
            raise ValueError('duplicate source/crop_id')
        if not isinstance(crop,list) or len(crop)!=4 or any(isinstance(x,bool) or not isinstance(x,int) for x in crop):
            raise ValueError('ROI coordinates must be four original-image integers')
        x0,y0,x1,y1 = crop
        if not (0<=x0<x1<=w and 0<=y0<y1<=h):
            raise ValueError('ROI outside original-image bounds or empty')
        box = np.asarray(roi.get('xyxy'),dtype=float)
        confidence = float(roi.get('confidence',float('nan')))
        if (box.shape!=(4,) or not np.isfinite(box).all() or not math.isfinite(confidence)
                or not 0<=confidence<=1 or not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h)):
            raise ValueError('invalid frozen locator box/confidence')
        dx,dy = .25*(box[2]-box[0]),.25*(box[3]-box[1])
        expected = [max(0,math.floor(box[0]-dx)),max(0,math.floor(box[1]-dy)),
                    min(w,math.ceil(box[2]+dx)),min(h,math.ceil(box[3]+dy))]
        if crop != expected:
            raise ValueError('ROI does not match frozen 25-percent locator crop contract')
        seen_crop.add((sid,crop_id))
        rois[sid].append(roi)

    for row in train_rows:
        sid = row['sample_id']
        if sid not in source or source[sid]['split']!='train' or row.get('split')!='train':
            raise ValueError('train ROI source/split mismatch')
        if str(row.get('video_id')) != str(source[sid]['video_id']):
            raise ValueError('train ROI video mismatch')
        if row.get('source_image_sha256') != source[sid]['image']['sha256']:
            raise ValueError('train ROI source image SHA mismatch')
        append_roi(sid,row['roi'])
    for row in dev_rows:
        sid = row['sample_id']
        if sid not in dev_ids or sid in seen_dev:
            raise ValueError('duplicate or non-development frame row')
        if str(row.get('video_id')) != str(source[sid]['video_id']):
            raise ValueError('development ROI video mismatch')
        seen_dev.add(sid)
        if not isinstance(row.get('predicted_rois'),list):
            raise ValueError('development predicted_rois list required, including genuine empty lists')
        rois[sid] = []
        for roi in row['predicted_rois']:
            append_roi(sid,roi)
    if seen_dev != dev_ids:
        raise ValueError('development ROI records must cover all development images')
    missing_train = sorted(sid for sid,r in source.items() if r['split']=='train' and sid not in rois)
    report = dict(source_count=len(records),development_source_count=len(dev_ids),
        development_frame_count=len(seen_dev),train_trace_roi_count=len(train_rows),
        development_roi_count=sum(len(rois[sid]) for sid in seen_dev),
        train_sources_without_trace=missing_train,train_sources_without_trace_count=len(missing_train),
        development_explicit_empty_roi_count=sum(not rois[sid] for sid in seen_dev),
        train_sampling_note='Frozen TRAIN trace omits three earlier GT-ambiguous zero-point crops; affects training sampling, not online GT routing. Missing train trace is explicitly allowed; not claimed to be all raw locator output.',
        no_video_or_encoded_image_split_leakage=True,
        development_image_identity_basis='Frozen dev-frames SHA plus exact sample_id/video join to frozen source manifest; frame cache itself has no image SHA field.')
    return dict(rois),report

def classify_candidates(points, manual, completeness):
    """One-to-one positives; uncertain near-duplicates are never negative labels."""
    decisions = {}
    for kind in ec.KINDS:
        pi = [i for i,p in enumerate(points) if p['kind'] == kind]
        gi = [i for i,p in enumerate(manual) if p['kind'] == kind]
        pxy = np.array([points[i]['xy_full'] for i in pi], float).reshape(-1,2)
        gxy = np.array([manual[i]['xy_original_px'] for i in gi], float).reshape(-1,2)
        distances = np.linalg.norm(pxy[:,None,:] - gxy[None,:,:], axis=-1)
        matched = dict(ec.gated_assignment(distances, distances <= 12))
        for j,i in enumerate(pi):
            if j in matched:
                decisions[i] = ('positive', gi[matched[j]])
            elif not completeness.get(kind, False):
                decisions[i] = ('skip_incomplete_manual_class', None)
            elif not gi or distances[j].min() > 20:
                decisions[i] = ('negative', None)
            else:
                decisions[i] = ('skip_duplicate_or_ambiguous_12_to_20', None)
    return decisions

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--train-rois', required=True)
    ap.add_argument('--dev-frames', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--max-images', type=int)
    ap.add_argument('--device', default='0')
    args = ap.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'manifest.jsonl').exists():
        raise ValueError('Refusing to overwrite an existing frozen manifest')
    if ec.sha256_file(Path(args.weights)) != MODEL_SHA or ec.sha256_file(Path(args.manifest)) != SOURCE_SHA:
        raise ValueError('source/model SHA mismatch')
    if ec.sha256_file(Path(args.train_rois)) != TRAIN_ROIS_SHA or ec.sha256_file(Path(args.dev_frames)) != DEV_FRAMES_SHA:
        raise ValueError('frozen train/development ROI manifest SHA mismatch')
    records = read_jsonl(args.manifest)
    rois,roi_source_audit = validate_roi_sources(records,read_jsonl(args.train_rois),read_jsonl(args.dev_frames))
    os.environ['YOLO_CONFIG_DIR'] = str(out/'ultralytics_config')
    Path(os.environ['YOLO_CONFIG_DIR']).mkdir(exist_ok=True)
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_OFFLINE'] = 'true'
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    train_groups = {r['video_id'] for r in records if r['split']=='train'}
    dev_groups = {r['video_id'] for r in records if r['split']=='development'}
    if train_groups & dev_groups:
        raise ValueError('video leakage')
    plan = dict(schema='point-patch-refiner-round5-data-v1', model_sha256=MODEL_SHA,
                source_sha256=SOURCE_SHA, confidence=.05, nms_iou=.7, cross_crop_radius_px=2,
                crop_contract=CROP_CONTRACT, positive_gate_px=12, negative_distance_gt_px=20,
                train_video_count=len(train_groups), dev_video_count=len(dev_groups),
                independent_blind_test=False, facelet_iou_certified=False,
                crop_source='frozen locator predictions; original pixels',
                roi_source_audit=roi_source_audit,
                supervision='manual points only; no teacher coordinates; ambiguous candidates skipped',
                source_manifests={k:{'path':v,'sha256':ec.sha256_file(Path(v))} for k,v in
                                  [('source',args.manifest),('train_rois',args.train_rois),('dev_frames',args.dev_frames)]})
    ec.write_json(out/'plan.json', plan)
    reader = ec.ImageReader(Path(args.manifest).parent)
    model = YOLO(args.weights)
    counts = Counter()
    offsets = defaultdict(list)
    selected = records[:args.max_images] if args.max_images else records
    for folder in ('patches','originals'):
        (out/folder).mkdir(exist_ok=True)
    try:
        with (out/'manifest.jsonl').open('w',encoding='utf8') as dst, (out/'candidate_audit.jsonl').open('w',encoding='utf8') as audit:
            for index, record in enumerate(selected):
                sid = record['sample_id']
                split = 'train' if record['split']=='train' else 'val'
                if record['split'] not in ('train','development'):
                    raise ValueError('unsupported split')
                bgr = reader.read(record)
                info = record['image']
                if info.get('zip_path'):
                    raw = reader.zips[info['zip_path']].read(info['member'])
                    suffix = Path(info['member']).suffix
                else:
                    p = Path(info.get('local_path') or info['path'])
                    raw = (p if p.is_absolute() else Path(args.manifest).parent/p).read_bytes()
                    suffix = p.suffix
                original = out/'originals'/(sid+suffix)
                original.write_bytes(raw)
                rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                points = []
                for roi in rois.get(sid,[]):
                    x0,y0,x1,y1 = map(int,roi['roi_xyxy'])
                    prediction = model.predict(bgr[y0:y1,x0:x1],imgsz=256,rect=False,conf=.05,iou=.7,
                                               device=args.device,half=False,verbose=False,max_det=300)[0]
                    boxes = prediction.boxes
                    for box,score,kind in zip(boxes.xyxy.cpu().numpy(),boxes.conf.cpu().numpy(),boxes.cls.cpu().numpy()):
                        points.append(dict(kind=ec.KINDS[int(kind)],xy_full=[float((box[0]+box[2])/2+x0),float((box[1]+box[3])/2+y0)],
                                           confidence=float(score),crop_id=roi['crop_id']))
                points = ec.deduplicate_points(points,2.)
                decisions = classify_candidates(points,record['points'],record.get('point_completeness',{}))
                rows_written=0
                for ci, candidate in enumerate(points):
                    reason,gt_idx = decisions[ci]
                    xy = candidate['xy_full']
                    if not (0 <= xy[0] <= bgr.shape[1]-1 and 0 <= xy[1] <= bgr.shape[0]-1):
                        reason='skip_outside_image'
                    counts[f'{split}/{reason}'] += 1
                    if not reason in ('positive','negative'):
                        continue
                    valid = reason=='positive'
                    gt = record['points'][gt_idx] if valid else None
                    delta = (np.asarray(gt['xy_original_px'])-xy).tolist() if valid else None
                    if valid:
                        offsets[f'{split}/{candidate["kind"]}'].append(float(np.linalg.norm(delta)))
                    patch = extract_patch_rgb(rgb,xy)
                    patch_id=f'{sid}_{ci:03d}'
                    pp=out/'patches'/(patch_id+'.png')
                    if not cv2.imwrite(str(pp),cv2.cvtColor(patch,cv2.COLOR_RGB2BGR)):
                        raise IOError('patch save failed')
                    ann=record['annotation']
                    label_path=ann.get('path') or str(ann['zip_path'])+'::'+str(ann['member'])
                    row=dict(schema='point-patch-refiner-v1',sample_id=patch_id,source_sample_id=sid,
                             image_path=str(original.relative_to(out)),image_sha256=info['sha256'],
                             image_width=record['image_width'],image_height=record['image_height'],
                             patch_path=str(pp.relative_to(out)),patch_sha256=ec.sha256_file(pp),
                             crop_contract=CROP_CONTRACT,patch_crosses_border=bool(patch_crosses_image_border(rgb.shape,xy)),
                             split=split,group_id=str(record['video_id']),
                             candidate=dict(x=xy[0],y=xy[1],kind=candidate['kind'],confidence=candidate['confidence'],
                                            source_model_sha256=MODEL_SHA,source='detector',crop_id=candidate['crop_id']),
                             target=dict(valid=valid,manual_point_id=str(gt['shape_index']) if valid else None,
                                         manual_xy=gt['xy_original_px'] if valid else None,offset_xy=delta),
                             provenance=dict(manual_label_path=label_path,manual_label_sha256=ann['sha256'],
                                             matching_gate_px=12,negative_min_distance_px=20,candidate_source_split=record['split']))
                    dst.write(json.dumps(row,ensure_ascii=False)+'\n')
                    rows_written+=1
                audit.write(json.dumps(dict(sample_id=sid,split=split,rois=len(rois.get(sid,[])),
                                            candidates=points,decisions=decisions,rows_written=rows_written))+'\n')
                counts[f'{split}/images']+=1
                if (index+1)%100==0:
                    dst.flush();audit.flush()
                    print(json.dumps(dict(progress=index+1,total=len(selected),counts=counts)),flush=True)
    finally:
        reader.close()
    summary=dict(plan=plan,counts=dict(counts),offset_px={k:ec.percentiles(v) for k,v in offsets.items()},
                 manifest_sha256=ec.sha256_file(out/'manifest.jsonl'),audit_sha256=ec.sha256_file(out/'candidate_audit.jsonl'),
                 completed=True,partial=bool(args.max_images))
    ec.write_json(out/'summary.json',summary)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    main()
