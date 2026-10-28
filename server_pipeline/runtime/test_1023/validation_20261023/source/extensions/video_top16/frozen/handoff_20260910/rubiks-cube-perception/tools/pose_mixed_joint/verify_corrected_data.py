"""Verify corrected inputs before allowing any solver accuracy comparison."""
import json, hashlib, collections
import numpy as np
from .common import DATA,RUN,ROOT,load,dump,csv_rows,status
from .geometry_audit import main as audit_geometry
from .audit_p0 import stratified

def main():
    data=RUN/'p0/consistent_visibility_500_v1'; out=RUN/'p0/corrected_verification'
    old={r['frame_key']:r['scene'] for r in load(DATA/'hidden_gt.jsonl')}
    gt=load(data/'hidden_gt.jsonl'); obs=load(data/'observations.jsonl')
    lin=load(data/'error_lineage.jsonl')
    assert len(gt)==len(obs)==len(lin)==500
    assert [r['frame_key'] for r in gt]==[r['frame_key'] for r in obs]==[r['frame_key'] for r in lin]
    changes=[]
    for row,o in zip(gt,obs):
        g=row['scene']; previous=old[row['frame_key']]
        for key in ('K','rvec_gt','tvec_gt','corners_xy','centers_xy'):
            np.testing.assert_allclose(g[key],previous[key],atol=1e-8,rtol=0)
        for key in ('axis','theta1_deg','theta2_deg','physical_to_slot'):
            assert g[key]==previous[key],(row['frame_key'],key)
        assert len(o['observed_rois'])==1
        changes.append(dict(frame_key=row['frame_key'],
            vertex_mask_changed=g['visible_corners']!=previous['visible_corners'],
            center_mask_changed=g['visible_centers']!=previous['visible_centers']))
    audit_geometry(data,out)
    geom=json.loads((out/'geometry_summary.json').read_text())
    assert geom['conflict_points']==0
    inventory=json.loads((RUN/'p0/baseline_inventory.json').read_text())
    unchanged=[]
    for item in inventory['source_files']:
        ok=hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest()==item['sha256']
        unchanged.append(ok)
        assert ok,'Concurrent or unintended source modification: '+item['path']
    csv_rows(out/'geometry_changes.csv',changes)
    counts=[(len(o['vertices_xy']),len(o['centers_xy'])) for o in obs]
    summary=dict(frames=500,geometry_and_pose_unchanged=True,legacy_sources_unchanged=all(unchanged),
        visibility_conflicts=0,mask_changed_frames=sum(r['vertex_mask_changed'] or r['center_mask_changed'] for r in changes),
        blocked_entries=sum(v<4 or c<1 for v,c in counts),
        point_compositions=dict(collections.Counter(str(x) for x in counts)),
        baseline_accuracy_on_corrected_data='NOT_YET_MEASURED')
    dump(out/'summary.json',summary)
    dump(RUN/'p0/diagnostic64_consistent_manifest.json',dict(seed=2026092332,
        frame_keys=stratified(obs,64,2026092332),selected_before_solver_results=True))
    dump(RUN/'execution_inputs.json',dict(active_data=str(data),original_data=str(DATA),
        original_baseline_hits=333,active_baseline_hits=None,
        reason='Perspective-facing consistency correction; compare algorithms on the same active input.',
        accuracy_contract=str(RUN/'p0/acceptance_contract.json')))
    status('p0','PASS_WITH_DOCUMENTED_CORRECTION',completed=['500_frame_entry_audit',
        'original_12_frame_replay','perspective_facing_tests','corrected_500_data_validation'],
        next='p1 paired input diagnostics',summary=summary,
        cautions=['Only 5/12 ordered candidate sequences reproduced exactly; 12/12 hit labels agree.',
                  'Original and corrected datasets must never be treated as identical inputs.'])
if __name__=='__main__': main()
