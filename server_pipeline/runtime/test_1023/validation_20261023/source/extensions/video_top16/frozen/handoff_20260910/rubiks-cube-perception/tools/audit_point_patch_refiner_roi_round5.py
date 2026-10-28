"""Read-only audit of already-frozen round-5 patch data and locator joins.

Reads source JSONL and frozen patch manifests only. It does not regenerate
patches, alter training labels, invoke inference or modify the frozen directory.
"""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import math
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prepare_point_patch_refiner_round5 import (
    MODEL_SHA,SOURCE_SHA,TRAIN_ROIS_SHA,DEV_FRAMES_SHA,read_jsonl,
    validate_roi_sources,classify_candidates)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(args):
    expected={'source':(args.manifest,SOURCE_SHA),'train_rois':(args.train_rois,TRAIN_ROIS_SHA),
              'dev_frames':(args.dev_frames,DEV_FRAMES_SHA),'weights':(args.weights,MODEL_SHA)}
    hashes={name:dict(path=str(path),sha256=digest(path),expected_sha256=value)
            for name,(path,value) in expected.items()}
    for name,item in hashes.items():
        if item['sha256']!=item['expected_sha256']:
            raise ValueError(name+' immutable SHA mismatch')
    source_rows=read_jsonl(args.manifest)
    source={row['sample_id']:row for row in source_rows}
    rois,roi_audit=validate_roi_sources(source_rows,read_jsonl(args.train_rois),read_jsonl(args.dev_frames))
    dataset=Path(args.dataset)
    summary=json.loads((dataset/'summary.json').read_text())
    for filename,key in [('manifest.jsonl','manifest_sha256'),('candidate_audit.jsonl','audit_sha256')]:
        if digest(dataset/filename)!=summary[key]:
            raise ValueError('frozen patch '+filename+' SHA mismatch')
    if not summary['completed'] or summary['partial']:
        raise ValueError('partial or incomplete frozen dataset')
    candidates=read_jsonl(dataset/'candidate_audit.jsonl')
    if len(candidates)!=len(source) or len({r['sample_id'] for r in candidates})!=len(source):
        raise ValueError('candidate audit does not cover every original image exactly once')
    expected_patches={}
    counts=Counter()
    ambiguities=[]
    for item in candidates:
        sid=item['sample_id']
        record=source[sid]
        split='train' if record['split']=='train' else 'val'
        if item['split']!=split or item['rois']!=len(rois.get(sid,[])):
            raise ValueError(sid+' candidate audit split/ROI count mismatch')
        by_crop={r['crop_id']:r for r in rois.get(sid,[])}
        decisions=classify_candidates(item['candidates'],record['points'],record.get('point_completeness',{}))
        for index,candidate in enumerate(item['candidates']):
            if candidate['crop_id'] not in by_crop:
                raise ValueError(sid+' candidate references absent frozen crop')
            xy=np.asarray(candidate['xy_full'],float)
            if xy.shape!=(2,) or not np.isfinite(xy).all():
                raise ValueError(sid+' nonfinite candidate')
            roi=by_crop[candidate['crop_id']]['roi_xyxy']
            if not (roi[0]<=xy[0]<=roi[2] and roi[1]<=xy[1]<=roi[3]):
                raise ValueError(sid+' candidate is not restored into its originating ROI')
            reason,gt_index=decisions[index]
            inside=0<=xy[0]<=record['image_width']-1 and 0<=xy[1]<=record['image_height']-1
            if not inside:
                reason='skip_outside_image'
            counts[split+'/'+reason]+=1
            if reason not in ('positive','negative'):
                continue
            patch_id=f'{sid}_{index:03d}'
            expected_patches[patch_id]=(record,candidate,reason,gt_index)
            if reason=='positive':
                distances=[float(np.linalg.norm(np.asarray(p['xy_original_px'])-xy))
                           for p in record['points'] if p['kind']==candidate['kind']]
                if sum(d<=12 for d in distances)>1:
                    ambiguities.append({'sample_id':patch_id,'nearest_distances_px':sorted(distances)[:2]})
            elif not record['point_completeness'].get('independently_verified',False):
                counts[split+'/negative_relies_on_task_completeness_assumption']+=1
    actual_rows=read_jsonl(dataset/'manifest.jsonl')
    if len(actual_rows)!=len(expected_patches) or len({r['sample_id'] for r in actual_rows})!=len(actual_rows):
        raise ValueError('frozen patch manifest coverage/duplicate mismatch')
    for row in actual_rows:
        record,candidate,reason,gt_index=expected_patches[row['sample_id']]
        expected_split='train' if record['split']=='train' else 'val'
        if (row['source_sample_id']!=record['sample_id'] or row['split']!=expected_split
                or str(row['group_id'])!=str(record['video_id'])
                or row['image_sha256']!=record['image']['sha256']
                or row['image_width']!=record['image_width'] or row['image_height']!=record['image_height']
                or row['provenance']['manual_label_sha256']!=record['annotation']['sha256']):
            raise ValueError(row['sample_id']+' source/provenance mismatch')
        c=row['candidate']
        if (c['source_model_sha256']!=MODEL_SHA or c['source']!='detector'
                or c['kind']!=candidate['kind'] or c['crop_id']!=candidate['crop_id']
                or [c['x'],c['y']]!=candidate['xy_full'] or c['confidence']!=candidate['confidence']):
            raise ValueError(row['sample_id']+' frozen candidate mismatch')
        target=row['target']
        if target['valid']!=(reason=='positive'):
            raise ValueError(row['sample_id']+' validity target mismatch')
        if reason=='positive':
            manual=record['points'][gt_index]
            expected_offset=np.asarray(manual['xy_original_px'])-candidate['xy_full']
            if (target['manual_xy']!=manual['xy_original_px']
                    or target['manual_point_id']!=str(manual['shape_index'])
                    or not np.array_equal(target['offset_xy'],expected_offset)):
                raise ValueError(row['sample_id']+' manual coordinate/offset mismatch')
        elif target['manual_xy'] is not None or target['offset_xy'] is not None:
            raise ValueError(row['sample_id']+' negative carries coordinate targets')
    return dict(schema='round5-frozen-roi-source-join-audit-v1',status='PASS',read_only=True,
        immutable_inputs=hashes,roi_source_audit=roi_audit,patch_rows=len(actual_rows),
        patch_manifest_sha256=digest(dataset/'manifest.jsonl'),candidate_audit_sha256=digest(dataset/'candidate_audit.jsonl'),
        candidate_counts=dict(counts),positive_candidates_with_multiple_same_kind_gt_within12=len(ambiguities),
        ambiguous_positive_examples=ambiguities[:30],
        limitations=['Positive associations use frozen maximum-cardinality/min-distance matching; multiple nearby GTs are reported, not relabeled by this audit.',
                     'Negative supervision inherits the visible-point-task completeness assumption; it is not independent per-image verification.',
                     'This audit verifies frozen manifest joins/coordinates/provenance; it does not newly re-hash every original/patch image or re-run the image detector.',
                     'No physical facelet identity/IoU or blind generalization claim.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','train-rois','dev-frames','weights','dataset'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(audit(args),indent=2,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
