"""Rejudge frozen final Top16 with layer, bbox and continuous GT coverage only."""
import json
from concurrent.futures import ProcessPoolExecutor
from tools.pose_joint_error.reevaluate_four_conditions import RUN, read, coverage_score
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction

SOURCE = RUN / 'p6/middle_refined_full512_v1'
OUT = RUN / 'p6/judge_without_angle_v1'


def evaluate(task):
    old, gt, pred = task
    by_id = {c['candidate_id']:c for c in pred['candidates']}
    assert len(by_id) == old['candidate_count']
    scene = None
    rows = []
    first = None
    calls = 0
    for original in sorted(old['candidates'],key=lambda c:c['rank']):
        c = dict(original)
        assert c['candidate_id'] in by_id
        assert by_id[c['candidate_id']]['rank'] == c['rank']
        c['pass_all'] = False
        c.pop('coverage_not_evaluated_reason', None)
        eligible = c.get('valid') and c['layer_pass'] and c['bbox_pass']
        if eligible and first is None:
            if c.get('coverage_pass') is None:
                if scene is None:
                    scene=scene_from_gt(gt['scene'])
                _, rendered=render_prediction(scene,by_id[c['candidate_id']],scale=1)
                assert rendered.status.value == 'OK'
                c.update(coverage_score(scene.gt_render,rendered,old['eval_ids']))
                calls+=1
            c['pass_all']=bool(c['coverage_pass'])
            if c['pass_all']:
                first=c['rank']
        else:
            c['not_checked_reason']='EARLIER_HIT' if eligible else 'LAYER_OR_BBOX_FAILED'
        rows.append(c)
    assert not old['top16_hit'] or first is not None
    return dict(frame_key=old['frame_key'],candidate_count=old['candidate_count'],
                old_top16_hit=old['top16_hit'],top16_hit=first is not None,
                first_hit_rank=first,candidates=rows,new_coverage_calls=calls)


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    old=read(SOURCE/'judge_rows.jsonl')
    pred={r['frame_key']:r for r in read(SOURCE/'predictions.jsonl')}
    gt={r['frame_key']:r for r in read(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')}
    assert len(old)==len(pred)==len(gt)==512
    old=sorted(old,key=lambda r:r['frame_key'])
    contract=dict(source=str(SOURCE),candidate_limit=16,angle_requirement=None,
        retained_rules=['Same layer mapping as four-condition evaluation',
            'abs(pred_bbox_area/GT_bbox_area - 1) <= 0.05',
            'Every evaluated GT facelet intersection/GT_area >= 0.50; continuous polygons; anonymous one-to-one matching; GT viewing angle >=80 degrees exempt'],
        static_rule='GT axis=None retains original layer_pass=True; no angle check',
        scope='Evaluation only; saved candidates and ranks unchanged. Existing coverage results reused; missing eligible coverage calculated. Angle errors retained only for diagnosis.')
    (OUT/'contract.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    rows=[]
    with ProcessPoolExecutor(max_workers=6) as pool, (OUT/'rows.jsonl').open('w',encoding='utf-8') as f:
        for row in pool.map(evaluate,[(r,gt[r['frame_key']],pred[r['frame_key']]) for r in old]):
            rows.append(row)
            f.write(json.dumps(row)+'\n')
            if len(rows)%64==0: print(f"Evaluated {len(rows)}/512",flush=True)
    failed=[r for r in rows if not r['top16_hit']]
    reasons={'no_candidate':[], 'layer':[], 'bbox':[], 'coverage':[]}
    for r in failed:
        valid=[c for c in r['candidates'] if c.get('valid')]
        if not r['candidate_count']: reason='no_candidate'
        elif not any(c['layer_pass'] for c in valid):reason='layer'
        elif not any(c['layer_pass'] and c['bbox_pass'] for c in valid):reason='bbox'
        else: reason='coverage'
        reasons[reason].append(r['frame_key'])
    summary=dict(total=512,old_hits=sum(r['old_top16_hit'] for r in rows),hits=512-len(failed),
                 rate=(512-len(failed))/512,top1_hits=sum(r['first_hit_rank']==1 for r in rows),
                 newly_passing=[r['frame_key'] for r in rows if r['top16_hit'] and not r['old_top16_hit']],
                 failures=[r['frame_key'] for r in failed],failure_reasons=reasons,
                 new_coverage_calls=sum(r['new_coverage_calls'] for r in rows))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    report=['# 去掉角度限制后的512帧复评','',
            f"使用同一批候选和原排名，Top16通过：{summary['old_hits']}/512 → {summary['hits']}/512（{summary['rate']:.2%}）。",
            f"第一名通过：{summary['top1_hits']}/512。新增通过{len(summary['newly_passing'])}帧，剩余{len(failed)}帧。",'',
            '保留转动层一致、框面积相对差≤5%、最差面片覆盖≥50%。覆盖使用连续相交面积/GT面积，保留80°侧视豁免。角度误差仅记录，不参与判定。','',
            '同一个候选须满足全部保留条件。沿用原有面积结果，补算此前因角度条件而未计算的面积；未重新求解或调整排序。','',
            '剩余失败按先检查无候选、再检查转动层、框面积、最后覆盖分类：']
    names={'no_candidate':'无候选','layer':'转动层不一致','bbox':'转动层一致，但框面积不合格','coverage':'转动层和框面积合格，但覆盖不足'}
    for k,v in reasons.items():report.append(f"- {names[k]}：{len(v)}帧；"+', '.join(x.split(':')[1] for x in v))
    report+=['','新增通过：'+', '.join(x.split(':')[1] for x in summary['newly_passing']),
             '', '此次提高来自验收条件放宽，不表示求解器本身的角度准确度提高。']
    (OUT/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
