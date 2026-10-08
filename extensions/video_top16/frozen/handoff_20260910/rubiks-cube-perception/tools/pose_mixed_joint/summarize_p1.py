"""Finish paired diagnostics; pool probing is explicitly offline and bounded."""
import json, csv
import numpy as np
from pathlib import Path
from .common import RUN,load,dump,csv_rows,status
from tools.pose_joint_error.run_visibility_validation import judge

def main():
    records=load(RUN/'p1/baseline/results.jsonl')
    assert len(records)==256 and not any('exception' in r for r in records)
    tables={c:{r['frame_key']:r for r in records if r['condition']==c}
            for c in ('A00','A10','A01','A11')}
    assert all(len(t)==64 for t in tables.values())
    keys=sorted(tables['A11']);rows=[]
    for key in keys:
        row=dict(frame_key=key)
        for c,t in tables.items():
            row[c+'_hit']=bool(t[key]['judge']['top16_hit'])
            row[c+'_first_rank']=t[key]['judge']['first_hit_rank']
        rows.append(row)
    csv_rows(RUN/'p1/paired_results.csv',rows)
    comparisons={}
    for a,b in [('A00','A10'),('A00','A01'),('A01','A11'),('A10','A11')]:
        comparisons[a+'_to_'+b]=dict(gains=[k for k in keys if not tables[a][k]['judge']['top16_hit'] and tables[b][k]['judge']['top16_hit']],
            losses=[k for k in keys if tables[a][k]['judge']['top16_hit'] and not tables[b][k]['judge']['top16_hit']])
    dump(RUN/'p1/paired_changes.json',comparisons)
    gt={r['frame_key']:r for r in load(RUN/'p1/A11/hidden_gt.jsonl')}
    failures=[tables['A11'][k] for k in keys if not tables['A11'][k]['judge']['top16_hit']]
    selected=[r for r in failures if any(c['source']!='global_prior' for c in r['retained_pool'])][:4]
    probes=[]
    for r in selected:
        k=r['frame_key'];formal={c['candidate_id'] for c in r['prediction']['candidates']}
        candidates=[dict(c) for c in r['retained_pool'] if c['source']!='global_prior' and c['candidate_id'] not in formal][:32]
        for i,c in enumerate(candidates,1): c['rank']=i
        result=judge(gt[k],dict(candidates=candidates))
        probes.append(dict(frame_key=k,checked=len(candidates),pool_total=r['pool_total_at_capture'],
            pool_saved=len(r['retained_pool']),offline_result=result,
            method='First 32 score-ranked non-prior candidates outside formal Top16; no GT candidate selection',
            exhaustive=False))
    dump(RUN/'p1/limited_pool_diagnosis.json',probes)
    constraint=json.loads((RUN/'p1/observability_summary.json').read_text())
    counts={c:sum(r['judge']['top16_hit'] for r in t.values()) for c,t in tables.items()}
    summary=dict(sample_size=64,solver_runs=256,condition_hits=counts,
        limited_pool_checked_frames=len(probes),pool_recoverable_frames=sum(p['offline_result']['top16_hit'] for p in probes),
        constraint_diagnostics=constraint,selection='Observation-composition stratified; not population-representative',
        uncertainty='Negative bounded pool probes do not prove absence of valid poses in the full pool.')
    dump(RUN/'p1/summary.json',summary)
    report=['# P1 配对诊断结果','',f'固定64帧，共256次原求解器运行；四组命中数：{counts}。',
        '样本按观测组成分层，偏重稀有输入，不能把这些比例当作整体500帧或真实视频成功率。',
        f'95个入口受限帧中，已知真实对应下局部满秩42帧、秩7为23帧、秩不超过6为30帧。',
        '局部约束充分不保证匿名对应搜索成功；局部低秩也不直接证明白模覆盖必然失败。',
        f'有限候选池检查{len(probes)}帧，其中{summary["pool_recoverable_frames"]}帧发现Top16外的合格候选。其余未经穷尽，不推断无解。',
        '64次固定真实对应、GT附近的数值诊断均未增加截平误差；这些姿态未进入正式求解。',
        '新求解分支仍未给出开发或独立确认成绩；下一步完成通用混合点调整与独立构造测试。']
    (RUN/'p1/failure_summary.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    status('p1','PASS_DIAGNOSTICS',summary=summary,next='p2 mixed-point refinement and independent tests')
if __name__=='__main__': main()
