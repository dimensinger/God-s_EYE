"""Real image context/local supervision with independent detector-candidate shifts."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
import prepare_point_patch_refiner_round5 as prior
from training.context_point_refiner_round6.patches import CROP_CONTRACT,CONTEXT_CONTRACT,extract_local_rgb,extract_context_rgb,candidate_metadata

AUDIT_SHA='005bbc33524fa37893f787ca07fb9bb2eea1ca1e391ecb6b5c9bc7982a6b1654'

def shifted_candidates(points, sample_id, augmentation_id):
    seed=int.from_bytes(hashlib.sha256(f'20260912-round6:{sample_id}:{augmentation_id}'.encode()).digest()[:8],'little')
    rng=np.random.default_rng(seed)
    magnitude={'original':0.,'shift4':4.,'shift8':8.}[augmentation_id]
    directions=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    result=[]
    for candidate in points:
        shift=(directions[int(rng.integers(4))]*magnitude).tolist()
        item=dict(candidate)
        item['base_candidate_xy']=candidate['xy_full'][:]
        item['applied_shift_xy']=shift
        item['xy_full']=(np.asarray(candidate['xy_full'])+shift).tolist()
        result.append(item)
    return result

def save_rgb(path,rgb):
    if not cv2.imwrite(str(path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):
        raise IOError(str(path))
    return prior.ec.sha256_file(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--experiment-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();b=args.experiment_root.resolve();out=args.output.resolve()
    if (out/'manifest.jsonl').exists():raise ValueError('do not overwrite frozen dataset')
    out.mkdir(parents=True,exist_ok=True)
    for name in ('patches','contexts'): (out/name).mkdir(exist_ok=True)
    paths={'source':b/'source_v2/data/unified_manifest.jsonl',
           'train_rois':b/'datasets/cube_points_roi_v3/predicted_training_rois.jsonl',
           'dev_frames':b/'evaluations/cube_points_roi_v3/roi_distill/best/frames.jsonl',
           'candidates':b/'datasets/point_patch_refiner_round5/candidate_audit.jsonl'}
    expected={'source':prior.SOURCE_SHA,'train_rois':prior.TRAIN_ROIS_SHA,'dev_frames':prior.DEV_FRAMES_SHA,'candidates':AUDIT_SHA}
    for name,path in paths.items():
        if prior.ec.sha256_file(path)!=expected[name]:raise ValueError(f'{name} SHA mismatch')
    records=prior.read_jsonl(paths['source'])
    rois,roi_audit=prior.validate_roi_sources(records,prior.read_jsonl(paths['train_rois']),prior.read_jsonl(paths['dev_frames']))
    candidates={r['sample_id']:r for r in prior.read_jsonl(paths['candidates'])}
    if set(candidates)!={r['sample_id'] for r in records}:raise ValueError('candidate/source coverage mismatch')
    plan=dict(schema='context-point-round6-data-plan-v1',source_sha256=expected,model_sha256=prior.MODEL_SHA,
              crop_contract=CROP_CONTRACT,context_contract=CONTEXT_CONTRACT,
              train_augmentations=['original','shift4','shift8'],val_augmentations=['original'],
              shift_policy='independent SHA-seeded cardinal direction per detector candidate; no GT input or GT recentering',
              assignment='one-to-one per source/augmentation/kind at <=12px; skip multi-GT within12; clear negatives >20px only in declared-complete classes',
              roi_audit=roi_audit,independent_blind_test=False,facelet_iou_accepted=False,
              source_image_policy='reuse SHA-verified unchanged encoded originals from prior extraction; no synthetic RGB',
              source_code_sha256={str(p.relative_to(ROOT)):prior.ec.sha256_file(p) for p in (Path(__file__),ROOT/'training/context_point_refiner_round6/patches.py')})
    prior.ec.write_json(out/'plan.json',plan)
    cv2.setNumThreads(1);counts=Counter();offsets={};examples=[]
    with (out/'manifest.jsonl').open('w',encoding='utf8') as dst,(out/'preparation_audit.jsonl').open('w',encoding='utf8') as audit:
        for ri,record in enumerate(records):
            sid=record['sample_id'];split='train' if record['split']=='train' else 'val'
            cached=candidates[sid]
            if cached['split']!=split:raise ValueError('candidate split mismatch')
            source=b/'datasets/point_patch_refiner_round5/originals'/(sid+Path(record['image']['member']).suffix)
            raw=source.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=record['image']['sha256']:raise ValueError('original SHA mismatch')
            bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2]!=(record['image_height'],record['image_width']):raise ValueError('image dimensions')
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            contexts={}
            for roi in rois.get(sid,[]):
                path=out/'contexts'/f'{sid}_{roi["crop_id"]}.png'
                context=extract_context_rgb(rgb,roi['roi_xyxy'])
                digest=save_rgb(path,context)
                contexts[roi['crop_id']]=(roi,path,digest)
            if len(contexts)!=cached['rois']:raise ValueError('ROI coverage differs from candidate cache')
            frame_counts=Counter()
            for aug in (('original','shift4','shift8') if split=='train' else ('original',)):
                points=shifted_candidates(cached['candidates'],sid,aug)
                decisions=prior.classify_candidates(points,record['points'],record.get('point_completeness',{}))
                for ci,candidate in enumerate(points):
                    reason,gt_index=decisions[ci];xy=candidate['xy_full']
                    if candidate['crop_id'] not in contexts:raise ValueError('untraceable candidate ROI')
                    if not (0<=xy[0]<=record['image_width']-1 and 0<=xy[1]<=record['image_height']-1):reason='skip_outside_image'
                    if reason=='positive':
                        nearby=sum(p['kind']==candidate['kind'] and np.linalg.norm(np.asarray(p['xy_original_px'])-xy)<=12 for p in record['points'])
                        if nearby>1:reason='skip_multiple_manual_points_within12'
                    counts[f'{split}/{aug}/{reason}']+=1;frame_counts[f'{aug}/{reason}']+=1
                    if reason not in ('positive','negative'):continue
                    valid=reason=='positive';gt=record['points'][gt_index] if valid else None
                    delta=(np.asarray(gt['xy_original_px'])-xy).tolist() if valid else None
                    patch=extract_local_rgb(rgb,xy)
                    rowid=f'{sid}_{aug}_{ci:03d}'
                    patch_path=out/'patches'/(rowid+'.png');patch_sha=save_rgb(patch_path,patch)
                    roi,context_path,context_sha=contexts[candidate['crop_id']]
                    meta=candidate_metadata(xy,candidate['kind'],roi['roi_xyxy'])
                    ann=record['annotation'];annpath=ann.get('path') or ann['zip_path']+'::'+ann['member']
                    row=dict(schema='context-point-refiner-v1',sample_id=rowid,source_sample_id=sid,augmentation_id=aug,
                             split=split,group_id=str(record['video_id']),image_path=str(source),image_sha256=record['image']['sha256'],
                             image_width=record['image_width'],image_height=record['image_height'],
                             crop_contract=CROP_CONTRACT,context_contract=CONTEXT_CONTRACT,
                             patch_path=str(patch_path.relative_to(out)),patch_sha256=patch_sha,
                             context_path=str(context_path.relative_to(out)),context_sha256=context_sha,
                             roi_id=candidate['crop_id'],roi_xyxy=roi['roi_xyxy'],metadata=meta.tolist(),
                             base_candidate_xy=candidate['base_candidate_xy'],applied_shift_xy=candidate['applied_shift_xy'],
                             candidate=dict(x=xy[0],y=xy[1],kind=candidate['kind'],confidence=candidate['confidence'],crop_id=candidate['crop_id'],source='detector',source_model_sha256=prior.MODEL_SHA),
                             target=dict(valid=valid,manual_point_id=str(gt['shape_index']) if valid else None,manual_xy=gt['xy_original_px'] if valid else None,offset_xy=delta),
                             provenance=dict(manual_label_path=annpath,manual_label_sha256=ann['sha256'],candidate_source_split=record['split'],matching_gate_px=12,negative_min_distance_px=20,augmentation='original detector or independent candidate translation; RGB remains real'))
                    dst.write(json.dumps(row,ensure_ascii=False)+'\n')
                    if valid:
                        norm=float(np.linalg.norm(delta));bucket='0_to_2' if norm<=2 else ('2_to_5' if norm<=5 else '5_to_12')
                        counts[f'{split}/positive_error/{bucket}']+=1
                        offsets.setdefault(f'{split}/{aug}/{candidate["kind"]}',[]).append(norm)
                    if len(examples)<4 or (split=='val' and not any(x['split']=='val' for x in examples)):examples.append(row)
            audit.write(json.dumps(dict(sample_id=sid,split=split,roi_count=len(contexts),counts=dict(frame_counts)))+'\n')
            counts[f'{split}/images']+=1
            if (ri+1)%200==0:
                dst.flush();audit.flush();print(json.dumps(dict(progress=ri+1,total=len(records))),flush=True)
    summary=dict(plan=plan,counts=dict(counts),offset_px={k:prior.ec.percentiles(v) for k,v in offsets.items()},
                 completed=True,manifest_sha256=prior.ec.sha256_file(out/'manifest.jsonl'),audit_sha256=prior.ec.sha256_file(out/'preparation_audit.jsonl'))
    prior.ec.write_json(out/'summary.json',summary);prior.ec.write_json(out/'examples.json',examples)
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
