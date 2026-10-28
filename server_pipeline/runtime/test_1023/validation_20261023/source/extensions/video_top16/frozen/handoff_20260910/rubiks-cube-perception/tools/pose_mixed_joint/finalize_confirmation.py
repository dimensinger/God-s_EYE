"""Read-only numerical/geometry audit and final acceptance of the frozen confirmation."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import hashlib,json,math,time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .common import RUN,load,dump,csv_rows,status
from .candidate_helpers import state
from .geometry_adapter import geometry
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.a192_pose_iou_validation.robust_d4_refine import match_state,project_state
from tools.a192_pose_iou_validation.candidate_visibility import ACTIVE_IMAGE,visibility_masks
from tools.a192_pose_iou_validation.candidate_cover import facelet_descriptor,polygon_match_distance
from tools.top64_uniform_error.solver import _legal

def wilson(hits,n):
    if not n: return None
    z=1.959963984540054;p=hits/n;denominator=1.+z*z/n
    center=(p+z*z/(2*n))/denominator
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return [center-half,center+half]

def main():
    out=RUN/'p5/paired_confirmation512_v1';data=RUN/'p5/confirmation512_v1'
    rows=load(out/'results.jsonl');summary=json.loads((out/'summary.json').read_text())
    assert len(rows)==512 and len({r['frame_key'] for r in rows})==512
    frozen=json.loads((RUN/'p5/frozen_balanced_solver.json').read_text())
    for source,digest in frozen['source_versions'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==digest,'Frozen code changed: '+source
    observations={r['frame_key']:r for r in load(data/'observations.jsonl')}
    failures=[];duplicates=[];counts=dict(baseline=0,new=0);g=geometry();start=time.perf_counter();work_max={}
    for row in rows:
        key=row['frame_key'];record=observations[key];sub=sub_observation(record,record['observed_rois'][0]);K=np.asarray(sub['K'],float)
        for name,prediction,verdict in (('baseline',row['baseline_prediction'],row['baseline_judge']),('new',row['prediction'],row['judge'])):
            candidates=prediction['candidates'];projections=[]
            if len(candidates)>16: failures.append(dict(frame_key=key,method=name,reason='TOO_MANY_CANDIDATES'))
            token=ACTIVE_IMAGE.set(tuple(sub['image_size']))
            try:
                for rank,c in enumerate(candidates,1):
                    counts[name]+=1;q=state(c);reasons=[]
                    if c['rank']!=rank: reasons.append('RANK_SEQUENCE')
                    if not np.isfinite(q).all() or not _legal(dict(q=q),g): reasons.append('ILLEGAL')
                    m=match_state(q,sub['vertices_xy'],sub['centers_xy'],K,g,3.,3.,saturation_radius_px=3.,correct_radius_px=5.)
                    if abs(m.cost_per_observation-c['point_cost'])>1e-7: reasons.append('POINT_COST')
                    if m.vertices.correct_count+m.centers.correct_count!=c['observation_support']: reasons.append('SUPPORT')
                    vv,cc=visibility_masks(q,K,g)
                    if any(j is not None and not vis[j] for cm,vis in ((m.vertices,vv),(m.centers,cc)) for j in cm.predicted_indices): reasons.append('HIDDEN_MATCH')
                    if reasons: failures.append(dict(frame_key=key,method=name,rank=rank,reasons=reasons))
                    projections.append((q,*project_state(q,K,g)))
                for i,(q,v,c) in enumerate(projections):
                    for j,(other,ov,oc) in enumerate(projections[:i]):
                        near=True
                        for left,right in ((v,ov),(c,oc)):
                            d=np.linalg.norm(left[:,None]-right[None,:],axis=2);ii,jj=linear_sum_assignment(d)
                            if d[ii,jj].max()>1e-6: near=False;break
                        if near and polygon_match_distance(facelet_descriptor(q,K),facelet_descriptor(other,K))<=1e-6:
                            duplicates.append(dict(frame_key=key,method=name,ranks=[j+1,i+1]))
            finally: ACTIVE_IMAGE.reset(token)
            checks=verdict.get('candidates',[])
            if [c['candidate_id'] for c in checks]!=[c['candidate_id'] for c in candidates]:
                failures.append(dict(frame_key=key,method=name,reason='JUDGE_CANDIDATE_ALIGNMENT'))
            passing=[c for c in checks if c.get('pass_all')]
            if bool(passing)!=bool(verdict['top16_hit']):
                failures.append(dict(frame_key=key,method=name,reason='FRAME_PASS_FLAG'))
            if passing:
                first=passing[0]
                if first['rank']!=verdict['first_hit_rank'] or abs(first['bbox_relative_difference'])>.05+1e-9:
                    failures.append(dict(frame_key=key,method=name,reason='PASS_BBOX_OR_RANK'))
                if not first.get('coverage_pass') or first.get('min_coverage',0)<.5-1e-9:
                    failures.append(dict(frame_key=key,method=name,reason='PASS_COVERAGE'))
            elif any(c.get('bbox_pass') and 'coverage_pass' not in c for c in checks):
                failures.append(dict(frame_key=key,method=name,reason='UNJUDGED_FAILED_CANDIDATE'))
        for field,value in row['prediction'].get('work_counts',{}).items():
            work_max[field]=max(work_max.get(field,0),value)
    for field,limit in (('systems',192),('proposals',512),('full_checks',128)):
        if work_max.get(field,0)>limit: failures.append(dict(reason='NEW_WORK_LIMIT',field=field))
    audit=dict(frames=len(rows),candidates=counts,passed=not failures and not duplicates,
        failures=failures,exact_duplicates=duplicates,new_work_max=work_max,elapsed_s=time.perf_counter()-start)
    dump(out/'output_audit.json',audit)
    summary['full_output_audit_pending']=False;summary['output_audit_pass']=audit['passed']
    summary['accuracy_pass']=summary['accuracy_pass'] and audit['passed']
    summary['conservative_release_pass']=summary['accuracy_pass'] and not summary['losses']
    summary['wilson95']=dict(new=wilson(summary['hits'],512),baseline=wilson(summary['baseline_hits'],512))
    summary['new_work_max']=work_max
    dump(out/'acceptance.json',summary)
    status('p5','ACCURACY_CONFIRMED' if summary['accuracy_pass'] else 'CONFIRMATION_NOT_PASSED',
        summary=summary,default_replaced=False,no_parameter_updates_on_confirmation=True)
    details=[];groups={}
    for r in rows:
        o=observations[r['frame_key']];nv,nc=len(o['vertices_xy']),len(o['centers_xy'])
        group='no_center' if nc==0 else 'mixed_entry' if nv<4 else 'legacy_entry'
        record=groups.setdefault(group,dict(frames=0,baseline_hits=0,hits=0))
        record['frames']+=1;record['baseline_hits']+=r['baseline_judge']['top16_hit'];record['hits']+=r['judge']['top16_hit']
        if r['judge']['top16_hit']!=r['baseline_judge']['top16_hit']:
            details.append(dict(frame_key=r['frame_key'],group=group,vertices=nv,centers=nc,
                baseline_hit=r['baseline_judge']['top16_hit'],new_hit=r['judge']['top16_hit'],
                baseline_rank=r['baseline_judge']['first_hit_rank'],new_rank=r['judge']['first_hit_rank']))
    dump(out/'group_summary.json',groups)
    if details: csv_rows(out/'gains_losses.csv',sorted(details,key=lambda r:r['frame_key']))
    acceptance='通过' if summary['accuracy_pass'] else '未通过'
    release='满足保守无退步条件，但默认入口尚未替换' if summary['conservative_release_pass'] else '不满足保守默认替换条件，保留为实验版本'
    ci=summary['wilson95']['new'];old_ci=summary['wilson95']['baseline']
    text=[
        '# MJP-R1 冻结版本与独立512帧确认结果',
        '',f'确认结论：**{acceptance}**。默认求解器未替换。',
        '', '## 同输入结果', '',
        '| 数据集 | 原基线Top16 | 新版本Top16 | 原基线Top1 | 新版本Top1 |',
        '|---|---:|---:|---:|---:|',
        '| 开发500帧 | 333/500（66.6%） | 385/500（77.0%） | 301/500 | 316/500 |',
        f"| 独立512帧 | {summary['baseline_hits']}/512（{summary['baseline_hits']/512:.2%}） | {summary['hits']}/512（{summary['hits']/512:.2%}） | {summary['baseline_top1']}/512 | {summary['top1']}/512 |",
        '',f"独立集新增成功{len(summary['gains'])}帧，新增失败{len(summary['losses'])}帧；任务异常{summary['errors']}项。",
        f'发布判断：{release}。',
        '',f'新方法样本比例的Wilson 95%区间为{ci[0]:.2%}—{ci[1]:.2%}；基线为{old_ci[0]:.2%}—{old_ci[1]:.2%}。',
        '通过整数门槛不表示总体准确率的95%下界超过75%，也不代表独立真实视频上的保证。',
    ]
    text.extend([
        '', '## 本轮实际改动',
        '1. 复现0331退步，确认原第15名零代价正确候选被较差的新候选挤出。',
        '2. 保留同等零代价的新解释，同时禁止较差证据挤占已填满的零代价候选集合；开发成绩374→375，无原成功帧退步。',
        '3. 将既有P3P任务改为尽早轮换六个角度。完整任务集合与工作量上限不变；开发成绩375→385，新增13帧、损失3个中间版本成功帧。相对原基线无退步。',
        '4. 一致误检目标三档对照均未提升Top16，未合入冻结版本；新的可行区间采样模块写入被拦截，没有创建或绕路执行。',
        '', '## 冻结、隔离与核查',
        '在确认集生成前冻结代码、配置和种子，生成后未调参。512个场景种子、精确姿态与已登记旧数据无重叠。',
        '新旧算法共享同一次B0输出，避免重跑波动混入增益。GT仅进入离线判分；推理入口只接收观测和相机。',
        '保持3px评分平台、5px匹配标准、最多16个合法候选、自身可见性及原框面积和面片覆盖验收。',
        f"逐候选核查：基线{counts['baseline']}个、新方法{counts['new']}个；核查结果{audit['passed']}，错误{len(failures)}项、完全重复{len(duplicates)}项。",
        f'分组结果：`{json.dumps(groups,ensure_ascii=False)}`。',
        '', '## 适用边界与速度',
        '数据是模拟几何加冻结真实误差库抽样。独立性针对场景／误差抽样，不代表从未参与视觉训练或选模的新真实视频。',
        '此生成器给每帧一个定位区域；没有据此证明完整定位器漏框和多区域真实分布的恢复率。低点数输入全部保留在分母。',
        '当前记录含共享B0、六进程竞争及离线判分，不能作为独占CPU下的端到端实时延迟。没有通过增加系统求解上限取得本轮收益。',
        '实验接口需每进程顺序调用或多进程隔离，尚未保证多线程安全；默认生产入口未替换。',
        '', '## 证据文件',
        '`p4/regression_audit_v1/`、`p4/evidence_retention500_v1/`、`p4/consistent_robust64_v1/`、`p4/full500_balanced_order_v1/`。',
        '`p5/frozen_balanced_solver.json`、`p5/confirmation512_v1/independence_checks.json`、`p5/confirmation512_v1/input_audit/summary.json`。',
        '`p5/paired_confirmation512_v1/results.jsonl`、`summary.json`、`acceptance.json`、`output_audit.json`、`gains_losses.csv`。',
        '', '已完成数据均保留，禁止重抽确认样本或把该集合重新用作本版本调参集。',
    ])
    (RUN/'FINAL_CONFIRMATION_REPORT_20260924.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(acceptance=summary,output_audit={k:v for k,v in audit.items() if k not in ('failures','exact_duplicates')})),flush=True)
if __name__=='__main__': main()
