"""Statistics from stored C1 angle outputs only; never executes the network."""
from pathlib import Path
import json
import re
import numpy as np
from tools.pose_speedup_v031.phase01 import write
ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/'artifacts/pose_speedup_v031/20260926_run001'
OUT = ROOT/'artifacts/pose_speedup_v032/20260926_run001/phase00'

def quantiles(values):
    a = np.asarray(values, float).ravel()
    a = a[np.isfinite(a)]
    return dict(n=len(a), **{f'p{p}':float(np.percentile(a,p)) if len(a) else None
                           for p in (0,10,50,90,100)})

def bins(values):
    a = np.abs(np.asarray(values, float)).ravel()
    return dict(le2=int((a<=2).sum()), gt2_le10=int(((a>2)&(a<=10)).sum()),
                gt10_le25=int(((a>10)&(a<=25)).sum()), gt25_le45=int((a>25).sum()))

def source_groups(candidates):
    return sorted({int(m.group(1)) for c in candidates
                   if (m:=re.search(r'C0_group([0-3])',str(c.get('source_key',''))))})

def periodic_error(pred, target):
    return np.abs((pred-target+45.)%90.-45.)

def main():
    with np.load(OLD/'phase04/C1/tune.npz', allow_pickle=False) as d:
        X,Y,M,A = (d[k] for k in ('X','Y','mask','angles'))
    A = np.degrees(A)
    archive = OLD/'phase04/C1/quality_selection/epoch_80/predictions'
    predicted = np.full((256,4,2), np.nan)
    frame_rows = []
    for i in range(256):
        parent = json.loads((archive/f'{i:04d}.json').read_text(encoding='utf-8'))
        initial = [e for e in parent['candidate_trace'] if e['stage']=='full_check'
                   and e.get('accepted') and e.get('source')=='L0_retrieval']
        kept = source_groups(initial)
        final = source_groups((parent.get('prediction') or {}).get('candidates',[]))
        groups = []
        for item in parent['proposal_details'].get('groups',[]):
            g = item['group']; p = np.asarray(item['angles_deg'], float)
            predicted[i,g] = p
            error = periodic_error(p[None,:], A[i])
            best = int(np.argmin(error.max(1)))
            triple = item.get('triple',[])
            compatible = [s for s in range(8) if len(triple)==3
                          and all(int(Y[i,s,j])==slot for j,slot in triple)]
            groups.append(dict(group=g, predicted_deg=p.tolist(),
                favorable_whole_sample_symmetry=best, favorable_target_deg=A[i,best].tolist(),
                favorable_error_deg=error[best].tolist(), triple_compatible_symmetries=compatible,
                joint_5=bool((error<=5).all(1).any()), joint_10=bool((error<=10).all(1).any()),
                triple_joint_10=bool(any((error[s]<=10).all() for s in compatible))))
