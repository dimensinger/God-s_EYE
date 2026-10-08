"""Apply v0.2 tolerance to saved paired judgments without rerunning inference."""
import argparse, collections, hashlib, json
from pathlib import Path
from .coverage_tolerance import compare
from tools.pose_speedup_v01.common import load, dump

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('Preserve prior assessments')
    rows=load(args.input)
    if len({r['frame_key'] for r in rows})!=len(rows): raise ValueError('Duplicate frame')
    output=[]
    for row in rows:
        stages=row['stages']; ref=row['reference_judge']
        complete=all(stages.get(k,{}).get('state')=='COMPLETE' for k in ('inference','judge','audit'))
        judged=stages.get('judge',{}).get('result',{})
        output.append(dict(frame_key=row['frame_key'],
            strict_reference_top16=ref.get('top16_hit',False),
            strict_new_top16=judged.get('top16_hit',False),
            strict_reference_top1=ref.get('first_hit_rank')==1,
            strict_new_top1=judged.get('first_hit_rank')==1,
            top16=compare(ref,judged,execution_ok=complete),
            top1=compare(ref,judged,top1=True,execution_ok=complete)))
    summary={key:dict(collections.Counter(r[key]['reason'] for r in output)) for key in ('top16','top1')}
    checks={key:dict(unacceptable=[r['frame_key'] for r in output if r[key]['acceptable'] is False],
        unresolved=[r['frame_key'] for r in output if r[key]['acceptable'] is None])
        for key in ('top16','top1')}
    document=dict(frames=len(rows),summary=summary,checks=checks,rows=output,
        strict_counts={key:sum(r[key] for r in output) for key in (
            'strict_reference_top16','strict_new_top16','strict_reference_top1','strict_new_top1')},
        source=str(args.input),input_digest=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        comparator_digest=hashlib.sha256(Path(__file__).with_name('coverage_tolerance.py').read_bytes()).hexdigest(),
        no_solver_rerun=True,GT_loaded=False,historical_judgments_modified=False,
        complete_comparison=all(not x['unresolved'] for x in checks.values()),
        comparable_subset_pass=all(not x['unacceptable'] for x in checks.values()))
    dump(args.output,document)
    print(json.dumps({k:v for k,v in document.items() if k!='rows'}),flush=True)
if __name__=='__main__': main()
