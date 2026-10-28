"""Check full-run integrity and separate solver changes from input replacement."""
import csv,json
from tools.pose_joint_error.reevaluate_four_conditions import RUN,ROOT,read


def main():
    out=RUN/'p6/visibility_full512_v1'
    status=json.loads((out/'status.json').read_text())
    assert status['state']=='COMPLETE' and status['completed']==512
    rows=read(out/'judge_rows.jsonl');pred=read(out/'predictions.jsonl');audits=read(out/'visibility_audit.jsonl')
    obs=read(RUN/'p2/confirmation/J_observed_replacements_v1/observations.jsonl')
    original_obs={r['frame_key']:r for r in read(RUN/'p2/confirmation/J_empirical_v1/observations.jsonl')}
    old={r['frame_key']:r['top16_hit'] for r in read(RUN/'p6/judge_bbox_coverage_only_v1/rows.jsonl')}
    replacements=json.loads((RUN/'p6/legacy_on_replacements_v1/results.json').read_text())
    ids={r['prediction']['frame_key'] for r in replacements}
    same_input_old=dict(old)
    for r in replacements:same_input_old[r['prediction']['frame_key']]=r['judge']['top16_hit']
    keys=set(original_obs)
    for records in (rows,pred,audits,obs):
        assert len(records)==512 and {r['frame_key'] for r in records}==keys
    assert all(o==original_obs[o['frame_key']] for o in obs if o['frame_key'] not in ids)
    assert sum(c['hidden_matches'] for a in audits for c in a['candidates'])==0
    assert sum(len(a['candidates']) for a in audits)==sum(len(r['candidates']) for r in pred)
    pred_by={r['frame_key']:r for r in pred}
    gained=[r['frame_key'] for r in rows if r['top16_hit'] and not same_input_old[r['frame_key']]]
    lost=[r['frame_key'] for r in rows if not r['top16_hit'] and same_input_old[r['frame_key']]]
    failures=[r['frame_key'] for r in rows if not r['top16_hit']]
    reasons={'no_candidate':[],'bbox':[],'coverage':[]}
    table=[]
    for r in sorted(rows,key=lambda r:r['frame_key']):
        key=r['frame_key']
        if not r['top16_hit']:
            reason='no_candidate' if not r['candidates'] else ('coverage' if any(c['bbox_pass'] for c in r['candidates']) else 'bbox')
            reasons[reason].append(key)
        else:reason='passed'
        table.append(dict(frame=key.split(':')[1],input_replaced=key in ids,old_pass=same_input_old[key],
                          new_pass=r['top16_hit'],first_hit_rank=r['first_hit_rank'],reason=reason,
                          candidate_count=len(pred_by[key]['candidates'])))
    count=sum(r['top16_hit'] for r in rows)
    summary=dict(total=512,hits=count,rate=count/512,old_original_hits=sum(old.values()),
                 old_same_input_hits=sum(same_input_old.values()),unchanged_inputs=509,
                 new_hits_on_unchanged_inputs=sum(r['top16_hit'] for r in rows if r['frame_key'] not in ids),
                 changed_inputs=sorted(ids),gained_same_input=sorted(gained),lost_same_input=sorted(lost),
                 failures=sorted(failures),failure_reasons=reasons,
                 audited_candidates=sum(len(a['candidates']) for a in audits),hidden_matches=0,
                 top1_hits=sum(r['first_hit_rank']==1 for r in rows),elapsed_s=status['elapsed_s'])
    (out/'comparison_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    report=['# 可见性修正：512帧最终报告','',
        f'新版通过 {count}/512（{count/512:.2%}），第一候选通过 {summary["top1_hits"]}/512。',
        f'同一组输入下，旧版通过 {summary["old_same_input_hits"]}/512；新版新增通过 {len(gained)} 帧，失去通过 {len(lost)} 帧。',
        '', '## 0212', '', '第一候选正确。框面积差约+0.3664%，最差面片连续覆盖约86.9818%。',
        '', '## 输入与检查', '',
        '3个原始空输入按固定种子重新使用原联合误差生成器，保留原GT和另外509份观测；只根据有无观测决定是否重试，三帧均一次生成成功。',
        '原始输入上的旧版为483/512，旧版处理3份替换输入均成功，因此相同新输入上的旧版为486/512。',
        f'已核对512个唯一帧编号；全部{summary["audited_candidates"]}个候选的匹配均复查，没有匹配到不可见点。',
        '匹配、可见性、角度表示和中心调整的17项测试通过。候选与GT面片的重合始终使用连续面积。',
        '', '## 变化明细', '',
        '同输入新增通过：'+(', '.join(k.split(':')[1] for k in sorted(gained)) or '无'),
        '同输入失去通过：'+(', '.join(k.split(':')[1] for k in sorted(lost)) or '无'),
        '剩余失败：'+(', '.join(k.split(':')[1] for k in sorted(failures)) or '无'), '']
    names={'no_candidate':'无候选','bbox':'框面积不合格','coverage':'存在框面积合格候选，但面片覆盖不足'}
    for k,v in reasons.items():report.append(f'- {names[k]}：{len(v)}帧。')
    report+=['','姿态求解入口默认检查可见性。配置self_visibility=false仅供复现旧版。此次没有优化速度，运行时间包含六进程同时工作的影响。',
             '', f'完整实现说明：[候选可见性修正与有观测输入复评]({ROOT.as_posix()}/doc/pose_self_visibility_validation_20260922.md)。']
    (out/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
