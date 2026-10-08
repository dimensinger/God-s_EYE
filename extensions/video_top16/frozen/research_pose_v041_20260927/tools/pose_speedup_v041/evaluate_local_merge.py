"""Check whether retaining baseline and local solutions together rescues large frames."""
import argparse
from .common import read,write
from .full500 import BASE,DATA,OUT,judge_until_hit
from .run_distance_ab100 import jsonl,sample_indices

ROOT=BASE/'local_so3'


def merge(baseline,local,baseline_slots):
    """Observation-only deterministic reservation, at most16 legal solutions."""
    b=baseline['prediction']['candidates'];a=local['prediction']['candidates']
    if not local['local_enabled']:return baseline['prediction']
    chosen=[];seen=set()
    for source in (b[:baseline_slots],a,b[baseline_slots:]):
        for c in source:
            key=tuple(round(float(v),7) for v in c['rvec']+c['tvec']+[c['theta1_deg'],c['theta2_deg']])
            if key in seen:continue
            seen.add(key);chosen.append(dict(c))
            if len(chosen)==16:break
        if len(chosen)==16:break
    for j,c in enumerate(chosen,1):c['rank']=j
    return dict(candidates=chosen,candidate_limit=16,empty_slots=16-len(chosen),status='LOCAL_MERGE')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--subset',choices=('fixed100','gt_large','full500'),required=True)
    parser.add_argument('--slots',type=int,nargs='+',choices=(0,8,12),default=[0,8,12])
    args=parser.parse_args();truth=jsonl(DATA/'hidden_gt.jsonl')
    ids=sample_indices() if args.subset=='fixed100' else ([i for i,g in enumerate(truth) if min(g['scene']['cube_bbox'][2:])>=400] if args.subset=='gt_large' else list(range(500)))
    summary={}
    for slots in args.slots:
        gained=[];lost=[];hits=0;baseline_hits=0
        for i in ids:
            b=read(OUT/'B'/f'{i:04d}.json');local_path=ROOT/'frames'/f'{i:04d}.json'
            if not local_path.exists():raise FileNotFoundError(local_path)
            local=read(local_path)
            if local['local_enabled']:
                prediction=merge(b,local,slots)
                result=judge_until_hit(prediction,truth[i])['top16']
            else:result=b['judgment']['top16']
            original=b['judgment']['top16'];hits+=result;baseline_hits+=original
            if result and not original:gained.append(i)
            if original and not result:lost.append(i)
        summary[str(slots)]=dict(n=len(ids),baseline_hits=baseline_hits,hits=hits,gained=gained,lost=lost)
        print(args.subset,slots,summary[str(slots)],flush=True)
    write(ROOT/f'{args.subset}_merge_diagnostic.json',summary)


if __name__=='__main__':main()
