"""93 fixed effective-record reassessment. Saved poses only; no inference."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
import argparse,copy,hashlib,importlib.util,json,shutil,subprocess,sys,time
from pathlib import Path
from query_policy import select_query
ROOT=Path(__file__).resolve().parents[3];P=Path(__file__).resolve().parents[1]

def effective_record_from_mapping(record,chosen):
    """Apply one previously fixed selection; no confidence decision here."""
    count=len(record['points']);mapping=chosen['selected_to_raw']
    if chosen['raw_count']!=count or chosen['selected_count']!=len(mapping):raise ValueError('Selection/record length mismatch')
    if mapping!=sorted(set(mapping)) or any(not isinstance(i,int) or not 0<=i<count for i in mapping):raise ValueError('Invalid original-order selection mapping')
    if chosen['removed_raw_indices']!=[i for i in range(count) if i not in mapping]:raise ValueError('Removed point list differs from mapping')
    mapping=chosen['selected_to_raw'];effective=copy.deepcopy(record)
    effective['points']=[copy.deepcopy(record['points'][i]) for i in mapping]
    native_to_raw=[i for kind in ['vertex','center'] for i in mapping if record['points'][i]['kind']==kind]
    meta={key:copy.deepcopy(chosen[key]) for key in ['policy','threshold','minimum_remaining_points','applied','raw_count','selected_count','selected_to_raw','removed_raw_indices','removed_points','reason']}
    # Saved query-policy removed points may be ROI coordinates; this record
    # contract explicitly persists original native points instead.
    meta['removed_points']=[dict(raw_index=i,point=copy.deepcopy(record['points'][i])) for i in chosen['removed_raw_indices']]
    meta.update(selection_coordinate_space='original native record; coordinates unchanged',native_diagnostic_to_raw=native_to_raw,
        native_diagnostic_to_effective=[mapping.index(i) for i in native_to_raw],native_diagnostic_order='all selected vertex points, then all selected center points',
        effective_query_order='selected original record order',excluded_numeric_penalty_added=False,
        model='fixed confidence validity selection, same active observations across pose/native/quality; raw audit retained')
    return effective,meta

def effective_record_from_policy(record,metadata=None,policy='confidence50'):
    """Select if absent; otherwise validate/apply the already saved selection."""
    if metadata is None:_,metadata=select_query({'points':copy.deepcopy(record['points'])},policy)
    else:
        if metadata['policy']!=policy:raise ValueError('Saved selection policy differs')
        # Validate the frozen decision without replacing its already-fixed map.
        eligible=[i for i,p in enumerate(record['points']) if float(p['confidence'])>=.5]
        expected=eligible if len(eligible)>=4 and len(eligible)<len(record['points']) else list(range(len(record['points'])))
        if metadata['selected_to_raw']!=expected:raise ValueError('Saved selection differs from fixed record policy')
    return effective_record_from_mapping(record,metadata)

def native_observation(record,K):
    grouped={kind:[{k:p[k] for k in ['xy_full','confidence','crop_side_x','crop_side_y'] if k in p} for p in record['points'] if p['kind']==kind] for kind in ['center','vertex']}
    return dict(frame_key=record['frame_key'],coordinate_space='native_pixels',K=K,image_size=record['image_size'],distortion_coefficients=[0.]*5,
        observed_rois=[dict(roi=record['roi_xyxy'],box_xyxy=record['locator_box_xyxy'],points=grouped)])

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,action='append',required=True);parser.add_argument('--name',required=True);parser.add_argument('--frames',default='');parser.add_argument('--cpu',type=int,default=3);args=parser.parse_args()
    if Path(args.name).name!=args.name:raise ValueError('Plain output name required')
    import psutil,numpy as np
    psutil.Process().cpu_affinity([args.cpu]);out=P/'runs'/args.name;out.mkdir(exist_ok=False)
    selected_ids=set(map(int,args.frames.split(','))) if args.frames else None
    inputs=[];seen=set()
    for source in args.input:
        for line in source.read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            if selected_ids is not None and row['frame_id'] not in selected_ids:continue
            if row['frame_id'] in seen:raise ValueError('Duplicate frame input')
            seen.add(row['frame_id']);inputs.append((source,row))
    if selected_ids is not None and seen!=selected_ids:raise ValueError('Requested diagnostic frame missing')
    spec=importlib.util.spec_from_file_location('original_reliability93',ROOT/'pc_afe_comparison_20261014/old_pipeline/core/module_c_pose/reliability.py');rel=importlib.util.module_from_spec(spec);spec.loader.exec_module(rel)
    os.environ['GODSEYE_CUBE_POLISH_LIBRARY']=str(ROOT/'handoff_20260910/rubiks-cube-perception/test/positionSolve/native/cube_polish.dll')
    worker=ROOT/'plans/yyf_noafe_frozen_20261014/tools/new_unverified/diagnostics_worker.py'
    child=subprocess.Popen([sys.executable,'-u',str(worker)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=sys.stderr,text=True,encoding='utf-8',bufsize=1,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));psutil.Process(child.pid).cpu_affinity([args.cpu])
    summary=dict(status='running',scope='saved fixed poses; fixed confidence50 effective observation reassessment only, no NN/LM/video/color/search',NN_calls=0,LM_calls=0,cpu=args.cpu,frames=0,raw_reliable=0,effective_reliable=0,rows=[],input_files=[dict(path=str(s),sha256=hashlib.sha256(s.read_bytes()).hexdigest()) for s in args.input])
    def save(): (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    save()
    try:
        with (out/'pose_results.jsonl').open('x',encoding='utf-8') as stream:
            for source,row in inputs:
                start=time.perf_counter();original=row['result'];record=row.get('raw_record',row['record'])
                effective,policy=effective_record_from_policy(record,None if original is None else original.get('query_policy'))
                new=copy.deepcopy(row);new.update(raw_record=copy.deepcopy(record),raw_result=copy.deepcopy(original),raw_reliability=copy.deepcopy(row.get('reliability')),record=copy.deepcopy(record))
                if original is not None:
                    canonical=original['raw_engine_prediction'];observation=native_observation(effective,row['K'])
                    child.stdin.write(json.dumps(dict(command='evaluate',observation=observation,prediction=canonical))+'\n');child.stdin.flush();answer=json.loads(child.stdout.readline())
                    if not answer['ok']:raise RuntimeError(answer['error'])
                    evaluation=answer['result'];result=copy.deepcopy(original)
                    result.update(evaluation);result['record']=copy.deepcopy(record);result['effective_record']=effective;result['effective_observation_policy']=policy
                    result['native_diagnostic_observation_index_space']='effective native vertex-first order; see effective_observation_policy.native_diagnostic_to_raw'
                    result['raw_engine_prediction_metadata_index_space']='unchanged original raw-record metadata; not native diagnostic order'
                    oldc=original['prediction']['candidates'];newc=result['prediction']['candidates'];assert len(oldc)==len(newc)
                    for a,b in zip(oldc,newc):
                        assert a['rank']==b['rank']
                        for key in ['rvec','tvec','theta1_deg','theta2_deg']:assert np.allclose(a[key],b[key],rtol=0,atol=1e-12),key
                    new['result']=result;new['reliability']=rel.assess_pose(result['prediction'],result['diagnostics'])
                else:new['effective_record']=effective;new['effective_observation_policy']=policy
                detail=dict(frame_id=row['frame_id'],raw_points=len(record['points']),effective_points=len(effective['points']),removed_raw_indices=policy['removed_raw_indices'],raw_reliable=bool((row.get('reliability') or {}).get('reliable')),effective_reliable=bool((new.get('reliability') or {}).get('reliable')),raw_top1_cost=(row.get('reliability') or {}).get('top1_cost'),effective_top1_cost=(new.get('reliability') or {}).get('top1_cost'),candidate_q_order_unchanged=True,diagnostic_seconds=time.perf_counter()-start)
                new['effective_reassessment']=detail;stream.write(json.dumps(new)+'\n');stream.flush();summary['rows'].append(detail);summary['frames']+=1;summary['raw_reliable']+=detail['raw_reliable'];summary['effective_reliable']+=detail['effective_reliable'];print(json.dumps(detail),flush=True)
        summary['status']='completed'
        if len(args.input)==1:
            for filename in ['camera.json','input_provenance.json']:
                src=args.input[0].parent/filename
                if src.exists():shutil.copyfile(src,out/filename)
    except BaseException as error:summary.update(status='failed',error=repr(error));raise
    finally:
        try:child.stdin.write('{"command":"close"}\n');child.stdin.flush()
        finally:child.wait(timeout=30);save()
if __name__=='__main__':main()
