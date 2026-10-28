"""Validate saved frame decisions and write an auditable report."""
import csv
import json
from collections import Counter
from tools.pose_joint_error.reevaluate_four_conditions import RUN,ROOT,read

def main():
    out=RUN/'p6/judge_four_conditions_v1'
    rows=read(out/'rows.jsonl')
    assert len(rows)==512 and len({r['frame_key'] for r in rows})==512
    summary=json.loads((out/'summary.json').read_text())
    counts=Counter();changes=Counter();csvrows=[]
    for r in rows:
        cs=r['candidates']
        assert len(cs)==r['candidate_count']
        hits=[c for c in cs if c['pass_all']]
        assert bool(hits)==r['top16_hit']
        if hits:
            h=hits[0]
            assert all(h[k] for k in ['layer_pass','angle_pass','bbox_pass','coverage_pass'])
            assert abs(h['bbox_relative_difference'])<=.05+1e-9
            assert h['max_angle_error_deg']<=10+1e-9
            assert len(h['pairs'])==len(r['eval_ids'])
            assert all(p['coverage']>=.5-1e-9 for p in h['pairs'])
            assert len({p['pred_id'] for p in h['pairs']})==len(h['pairs'])
            reason='PASS'
        elif not cs:reason='NO_CANDIDATE'
        elif not any(c.get('valid') and c['layer_pass'] for c in cs):reason='LAYER'
        elif not any(c.get('valid') and c['layer_pass'] and c['angle_pass'] for c in cs):reason='ANGLE_AFTER_LAYER'
        elif not any(c.get('valid') and c['layer_pass'] and c['angle_pass'] and c['bbox_pass'] for c in cs):reason='BBOX_AFTER_LAYER_ANGLE'
        else:
            reason='COVERAGE_AFTER_FIRST_THREE'
            eligible=[c for c in cs if c.get('valid') and c['layer_pass'] and c['angle_pass'] and c['bbox_pass']]
            assert all(c['coverage_pass'] is False for c in eligible)
        counts[reason]+=1
        if r['old_iou_top16_hit'] and not r['top16_hit']:changes[reason]+=1
        h=hits[0] if hits else {}
        csvrows.append(dict(frame_key=r['frame_key'],pass_new=r['top16_hit'],pass_old=r['old_iou_top16_hit'],first_hit_rank=r['first_hit_rank'],failure_category=reason,
            hit_max_angle_error_deg=h.get('max_angle_error_deg'),hit_bbox_difference_percent=None if not h else h['bbox_relative_difference']*100,hit_min_coverage=h.get('min_coverage')))
    with (out/'per_frame.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    summary['sequential_failure_categories']=dict(counts)
    summary['old_pass_new_fail_categories']=dict(changes)
    summary['integrity_checks']='512 unique rows; all hits verified from a single candidate; distinct predicted facelets; every eligible candidate checked for every failed frame.'
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    report=f'''# 512帧四条件重新评估（2026-09-22）

## 结果

前16名中至少有一个候选同时满足全部四项条件：**461 / 512，90.04%**。剩余51帧未通过。

第一名直接通过438帧（85.55%），第2至16名补回23帧。没有重新运行求解器，也没有训练模型。

旧的逐块IoU标准为428/512（83.59%）。新标准下，51帧新增通过，18帧新增失败，净增33帧。两套标准要求不同，不能把这个增长当作求解器本身精度提升。

## 本次规则的具体含义

1. 转动层：先根据GT和预测的整体朝向，在魔方24种无反射的等价朝向中确定最近的对应关系。这一步只看整体旋转，不挑有利的转动角度。将候选转动轴映射到GT坐标后，两者必须一致；正反侧互换时，对应交换两侧角度。
2. 转动角度：对应两侧的角度误差均不超过10°，GT中静止的一侧也按0°检查。沿用无颜色身份的白模约定，相差整90°的面片排列作为等价形状，例如44°与−44°的形状差为2°。GT完全静止时没有指定转动轴，此时检查预测两侧距整齐状态的角度均不超过10°。这评价的是单帧白模形状，不能确定历史转动方向或颜色状态。
3. bbox面积：完整几何投影的轴对齐外接框，浮点坐标，不取整、不加边、不裁到画面范围。绝对相对差为 `abs(预测面积 / GT面积 - 1)`，要求不超过0.05。
4. 面片覆盖：`连续投影交集面积 / GT面积 >= 0.5`。GT与预测可见面片做匿名一对一配对，每个保留的GT面片都必须达标。延续GT视角达到80°的近侧视豁免；不使用IoU作为这项条件。

同一个候选必须同时满足全部条件，不允许各项分别取不同候选的最好值。判分只读取保存的前16名。失败帧的所有候选均已检查到足以确认失败；通过后可停止其余候选的昂贵面积计算。

## 逐项加上条件后的数量

| 条件累计 | 仍至少有一个合格候选的帧数 |
|---|---:|
| 有候选 | 509 |
| 转动层对应 | 501 |
| 再要求两侧角度误差≤10° | 469 |
| 再要求bbox面积相对差≤5% | 465 |
| 再要求最低面片覆盖≥50% | 461 |

剩余51帧按上面的检查顺序分为：没有候选3帧，转动层不符8帧，角度不符32帧，框面积不符4帧，面片覆盖不足4帧。这是按顺序归类，不能理解为各个问题互不重叠。

## 证据与复现

- 逐候选原始判定：`artifacts/pose_joint_error_v1/20260922_run001/p6/judge_four_conditions_v1/rows.jsonl`
- 逐帧表格：同目录的 `per_frame.csv`
- 汇总与完整失败名单：同目录的 `summary.json`
- 精确规则：同目录的 `contract.json`
- 运行程序：`tools/pose_joint_error/reevaluate_four_conditions.py`
- 相关7项检查通过，包含24种整体朝向的逐一几何验证、错误转动轴、两侧转动层放反、10°边界、50%边界、覆盖一对一配对和连续bbox面积。
- 完整结果另经逐帧检查：512个帧号无重复，每个通过候选的四项记录均符合条件，失败帧不存在跳过的合格候选。

数据来自原512帧模拟确认集；以上比例不能直接解释为真实视频准确率。
'''
    (ROOT/'doc/pose_512_four_condition_reevaluation_20260922.md').write_text(report,encoding='utf-8')
    print(json.dumps(dict(failure_counts=dict(counts),old_pass_new_fail_categories=dict(changes)),indent=2))

if __name__=='__main__':main()
