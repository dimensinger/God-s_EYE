"""Read-only reconstruction of all existing training labels; no model execution."""
from pathlib import Path
import hashlib
import json
import numpy as np
from tools.pose_speedup_v031.phase04_data import sources, load_rows, features_and_labels
from tools.pose_speedup_v031.phase04_c1_data import equivalent_targets
from tools.pose_speedup_v031.phase01 import write
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'artifacts/pose_speedup_v031/20260926_run001'
RUN=ROOT/'artifacts/pose_speedup_v032/20260926_run001'
FIELDS=('X','Y','mask','angles','template_uv')

def main():
    with np.load(OLD/'phase04/C0/train.npz',allow_pickle=False) as d:
        original={k:d[k].copy() for k in FIELDS}
    with np.load(OLD/'phase04/C1/train.npz',allow_pickle=False) as d:
        equivalent={k:d[k].copy() for k in FIELDS}
    counts={f'{name}_{k}':0 for name in ('C0','C1') for k in FIELDS}
    errors=[]; index=0; maximum_mapping=0.; maximum_projection=0.; provenance=[]
    for root in sources():
        versions={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                  for name in ('observations.jsonl','hidden_gt.jsonl','error_lineage.jsonl')}
        rows=load_rows(root)
        provenance.append(dict(path=str(root),rows=len(rows),versions=versions))
        for obs,truth,lineage in rows:
            x,y,m,a,uv,truncated,projection=features_and_labels(obs,truth,lineage)
            yy,aa,uu,mapping_error=equivalent_targets(np.r_[np.zeros(6),a],y,uv)
            expected_original=dict(zip(FIELDS,(x,y,m,a,uv)))
            expected_equivalent=dict(zip(FIELDS,(x,yy,m,aa.astype(np.float32),uu)))
            changed=[]
            for name,stored,expected in [('C0',original,expected_original),('C1',equivalent,expected_equivalent)]:
                for key in FIELDS:
                    if not np.array_equal(stored[key][index],expected[key]):
                        counts[f'{name}_{key}']+=1
                        changed.append(f'{name}_{key}')
            if changed:
                errors.append(dict(index=index,source=str(root),frame_key=obs['frame_key'],fields=changed))
            maximum_mapping=max(maximum_mapping,float(mapping_error))
            maximum_projection=max(maximum_projection,*projection.values())
            index+=1
            if index%2048==0: print('LABELS_CHECKED',index,'mismatches',sum(counts.values()),flush=True)
    assert index==16384==len(original['X'])==len(equivalent['X'])
    summary=dict(rows=index,all_fields_exact=not errors,mismatches_by_field=counts,
        mismatch_rows=errors,max_canonical_projection_error_px=maximum_projection,
        max_equivalent_mapping_error=maximum_mapping,sources=provenance,
        original_files_modified=False,network_executed=False,holdout192_read=False)
    write(RUN/'phase00/full_training_label_checks.json',summary)
    print('COMPLETE',index,'all_fields_exact',not errors,'mapping_error',maximum_mapping,flush=True)

if __name__=='__main__':
    main()
