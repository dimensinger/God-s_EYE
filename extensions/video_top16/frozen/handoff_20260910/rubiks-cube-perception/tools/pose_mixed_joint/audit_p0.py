"""Audit saved baseline and choose samples without consulting success labels."""
import collections, hashlib, platform, shutil, subprocess, sys, os
import numpy as np
import cv2, scipy
from .common import ROOT, DATA, BASE, RUN, load, dump, csv_rows, status
from tools.pose_joint_error.run_p3_baseline import sub_observation

def composition(o):
    counts = [(len(b.get('points', {}).get('vertex', [])),
               len(b.get('points', {}).get('center', [])))
              for b in o.get('observed_rois', [])]
    return (len(counts), tuple(counts))
def stratified(records, count, seed):
    rng = np.random.default_rng(seed); buckets = collections.defaultdict(list)
    for o in sorted(records, key=lambda x: x['frame_key']):
        buckets[composition(o)].append(o['frame_key'])
    keys = sorted(buckets); rng.shuffle(keys)
    for values in buckets.values(): rng.shuffle(values)
    result = []
    while len(result) < count:
        for key in keys:
            if buckets[key]: result.append(buckets[key].pop())
            if len(result) == count: break
    return result

def main():
    status('p0', 'RUNNING', completed=['run_directory_created'],
           pending=['entry_audit', 'geometry_audit', '12_frame_replay'])
    obs = load(DATA/'observations.jsonl'); pred = load(BASE/'predictions.jsonl')
    judge = load(BASE/'judge_rows.jsonl'); analysis = load(BASE/'frame_analysis.jsonl')
    maps = [{r['frame_key']: r for r in seq} for seq in (obs,pred,judge,analysis)]
    assert all(len(m)==len(s)==500 for m,s in zip(maps,(obs,pred,judge,analysis)))
    assert all(set(m)==set(maps[0]) for m in maps)
    om, pm, jm, am = maps; rows = []
    for o in obs:
        k=o['frame_key']; p=pm[k]; j=jm[k]; a=am[k]
        assert len(p['candidates'])<=16
        assert j['top16_hit']==a['hit']
        assert j['first_hit_rank']==a['first_hit_rank']
        eligible=[]; counts=[]
        for b in o.get('observed_rois',[]):
            sub=sub_observation(o,b); nv=len(sub['vertices_xy']); nc=len(sub['centers_xy'])
            eligible.append(nv>=4 and nc>=1); counts.append((nv,nc))
        rows.append(dict(frame_key=k,roi_count=len(counts),composition=str(counts),
            eligible_any_roi=any(eligible),observed_points=sum(v+c for v,c in counts),
            hit=bool(j['top16_hit']),first_hit_rank=j['first_hit_rank'],
            prior_only=bool(p['candidates']) and all(c['source']=='global_prior' for c in p['candidates']),
            candidate_count=len(p['candidates'])))
    blocked=[r for r in rows if not r['eligible_any_roi']]
    summary=dict(frames=500,hits=sum(r['hit'] for r in rows),
        top1_hits=sum(r['first_hit_rank']==1 for r in rows),blocked=len(blocked),
        blocked_hits=sum(r['hit'] for r in blocked),blocked_all_prior=sum(r['prior_only'] for r in blocked),
        blocked_ge5=sum(r['observed_points']>=5 for r in blocked),
        roi_histogram=dict(collections.Counter(r['roi_count'] for r in rows)))
    assert summary['hits']==333 and summary['top1_hits']==307
    csv_rows(RUN/'p0/entry_audit.csv',rows); dump(RUN/'p0/entry_summary.json',summary)
    for n,seed,label in [(12,2026092331,'replay12'),(64,2026092332,'diagnostic64')]:
        dump(RUN/('p0/'+label+'_manifest.json'),dict(seed=seed,selection='observation_composition_round_robin',frame_keys=stratified(obs,n,seed)))
    git=lambda *a: subprocess.run(['git',*a],cwd=ROOT,capture_output=True,text=True,encoding="utf-8",errors="replace").stdout
    sources=['tools/top64_uniform_error/solver.py',
        'tools/pose_joint_error/run_p3_baseline.py','tools/pose_joint_error/run_visibility_validation.py',
        'tools/pose_joint_error/reevaluate_four_conditions.py',
        'tools/pose_joint_error/generate_realistic_joint_error_500.py',
        'tools/a192_pose_iou_validation/robust_d4_refine.py',
        'tools/a192_pose_iou_validation/robust_d4_matching.py',
        'tools/a192_pose_iou_validation/candidate_visibility.py',
        'tools/a192_pose_iou_validation/scene_generator.py','core/utils/cube_model.py']
    source_rows=[]
    for name in sources:
        p=ROOT/name; raw=p.read_bytes(); target=RUN/'p0/source_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,target)
        source_rows.append(dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    dump(RUN/'p0/baseline_inventory.json',dict(python=sys.version,executable=sys.executable,
        versions=dict(numpy=np.__version__,opencv=cv2.__version__,scipy=scipy.__version__),
        cpu=platform.processor(),logical_cpus=os.cpu_count(),platform=platform.platform(),
        git_head=git('rev-parse','HEAD').strip(),git_status=git('status','--short','--untracked-files=no'),
        source_files=source_rows,input_path=str(DATA),baseline_path=str(BASE),
        command='python -m tools.pose_mixed_joint.audit_p0'))
    (RUN/'p0/tracked_diff.patch').write_text(git('diff','--',*sources),encoding='utf-8')
    dump(RUN/'p0/acceptance_contract.json',dict(top16=16,saturation_px=3,match_px=5,
        bbox_abs_relative_max=.05,bbox_atol=1e-9,coverage_min=.5,view_exemption_deg=80,
        require_layer_or_angle=False,judge='tools.pose_joint_error.run_visibility_validation.judge',
        retain_all_frames=True,development_target=376,confirmation_target=385))
    shutil.copy2(BASE/'config.json',RUN/'p0/baseline_config.json')
    status('p0','AUDIT_DONE_GEOMETRY_REPLAY_PENDING',entry_summary=summary,
           pending=['geometry_audit','12_frame_replay'],next='geometry_audit')
if __name__=='__main__': main()
