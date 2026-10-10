"""Audit completed full solve and paired candidate acceptance records."""
import csv
import json
from collections import Counter
import numpy as np
from tools.pose_joint_error.reevaluate_four_conditions import RUN,ROOT,read

def main():
    out=RUN/'p6/middle_refined_full512_v1'
    assert json.loads((out/'status.json').read_text())['state']=='COMPLETE'
    summary=json.loads((out/'summary.json').read_text())
    indexed=lambda path:{r['frame_key']:r for r in read(path)}
    pred=indexed(out/'predictions.jsonl');judges=indexed(out/'judge_rows.jsonl')
    before=indexed(out/'before_middle_judge_rows.jsonl')
    old=indexed(RUN/'p6/judge_four_conditions_v1/rows.jsonl')
    assert len(pred)==len(judges)==len(before)==len(old)==512
    assert pred.keys()==judges.keys()==before.keys()==old.keys()
    reasons=Counter();csvrows=[]
    for key,r in sorted(judges.items()):
        assert len(pred[key]['candidates'])<=16
        cs=r['candidates'];hit=next((c for c in cs if c['pass_all']),None)
        assert bool(hit)==r['top16_hit']
        if hit:
            assert all(hit[k] for k in ['layer_pass','angle_pass','bbox_pass','coverage_pass'])
            assert len(hit['pairs'])==len(r['eval_ids'])
            assert len(set(p['pred_id'] for p in hit['pairs']))==len(hit['pairs'])
            assert min(p['coverage'] for p in hit['pairs'])>=.5-1e-9
            reason='PASS'
        elif not cs:reason='NO_CANDIDATE'
        elif not any(c.get('valid') and c['layer_pass'] for c in cs):reason='LAYER'
        elif not any(c.get('valid') and c['layer_pass'] and c['angle_pass'] for c in cs):reason='ANGLE'
        elif not any(c.get('valid') and c['layer_pass'] and c['angle_pass'] and c['bbox_pass'] for c in cs):reason='BBOX'
        else:
            reason='COVERAGE'
            assert all(c['coverage_pass'] is False for c in cs if c.get('valid') and c['layer_pass'] and c['angle_pass'] and c['bbox_pass'])
        reasons[reason]+=1
        csvrows.append(dict(frame_key=key,old_hit=old[key]['top16_hit'],angle_fixed_hit=before[key]['top16_hit'],new_hit=r['top16_hit'],first_hit_rank=r['first_hit_rank'],reason=reason,**pred[key]['middle_stats']))
    with (out/'per_frame.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
    allstats=[r['middle_stats'] for r in pred.values()];active=[r['elapsed_ms'] for r in allstats if r['attempted']]
    summary.update(rate=summary['hits']/512,sequential_failure_categories=dict(reasons),
        frames_middle_attempted=sum(r['attempted']>0 for r in allstats),
        frames_with_selected_middle=sum(any(c['source']=='middle_center' for c in r['candidates']) for r in pred.values()),
        conditional_middle_ms_quantiles_under_parallel_load={str(q):float(np.quantile(active,q)) for q in [.5,.95,1.]} if active else {},
        integrity_checks='512 unique frame keys aligned; <=16 candidates; a single candidate meets all four conditions; all eligible candidates exhausted for failures.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    text=f'''# 中间层修正接入与512帧完整重跑（2026-09-22）

## 完成范围

重新读取原512帧观测，完整运行求解器并重新生成前16名候选，再按已确认的四条件评估。数据包含493帧单区域、16帧双区域、3帧无区域，继续使用原多区域合并代码，无区域不补造候选。

启用之前的角度边界修复，并接入有条件的中间层调整。每个ROI最多尝试4个最终候选，只处理有至少4个5px内匹配角点且有侧面中心残差在3至15px之间的候选。固定当前中心点对应关系，用37点批量投影及一维局部搜索调中间层；两侧角点集合保持。保留3px误差饱和与原误差代价。

修正后重新匹配全部观测：几何不合法、匹配支持数减少、代价没有下降的结果不加入候选池。原候选始终留在池中，新旧候选按原规则共同排序去重并选最多16个。最终16名仍可能有替换，所以保留原候选本身不等于保证每个原候选进入最终输出。

候选生成和调整只用观测，GT只用于事后的评估。四项标准没有调整，仍为：转动层在统一白模坐标下对应、两侧角度误差均≤10°、bbox绝对相对面积差≤5%、保留面片的连续交集面积/GT面积均≥50%，延续80°豁免。

## 完整结果

| 候选管线 | 通过帧数 |
|---|---:|
| 原冻结候选池 | 461 / 512 |
| 角度修复后、中间层调整前 | {summary['angle_fixed_before_middle_hits']} / 512 |
| 接入中间层调整后的最终结果 | {summary['hits']} / 512（{summary['hits']/512:.2%}） |

最终第一名直接通过{summary['top1_hits']}帧。相较旧冻结候选池，新增通过{len(summary['gained_vs_frozen'])}帧，新增失败{len(summary['lost_vs_frozen'])}帧。

只比较同一次求解中“中间层修正前后”的候选快照：新增通过{len(summary['gained_by_middle'])}帧，新增失败{len(summary['lost_by_middle'])}帧。该对照不重复求解，其ROI合并和最终排序使用相同代码。

按层、角度、bbox、覆盖的检查顺序分类：{dict(reasons)}。这只是依次归类，不表示不同问题互斥。

## 新增工作和耗时

共{summary['frames_middle_attempted']}帧触发中间层尝试，{summary['attempted']}个候选尝试、{summary['accepted']}个候选通过观察证据检查加入池，{summary['frames_with_selected_middle']}帧的最终Top16包含修正候选。

全部512帧的新增中间层步骤p50/p95/最大值（毫秒）：{summary['middle_ms_quantiles']}。

只统计实际尝试修正的帧，p50/p95/最大值（毫秒）：{summary['conditional_middle_ms_quantiles_under_parallel_load']}。

本次使用6个进程并行完成，单帧完整求解时间和新增步骤时间受CPU争用影响，不能把这些数字当作独占CPU下的实时延迟或稳定速度保证。完整任务总耗时约{summary['elapsed_s']/60:.2f}分钟，含两套候选的几何评估；原始逐帧耗时均有记录。

## 文件与复现

结果目录：`artifacts/pose_joint_error_v1/20260922_run001/p6/middle_refined_full512_v1/`。

- `config.json`：实际运行配置。
- `predictions.jsonl`：重新求解的最终候选；`before_middle_predictions.jsonl`：同次求解、修正前快照。
- `judge_rows.jsonl`、`before_middle_judge_rows.jsonl`：两套候选四条件逐项结果。
- `summary.json`、`per_frame.csv`：完整汇总及逐帧变化。
- `tools/pose_joint_error/run_middle_refined_512.py`：完整重跑程序。
- `tools/a192_pose_iou_validation/middle_center_refine.py`：中间层修正实现。

已有候选管线6项、角度专项2项、中间层专项2项检查通过。结果文件另逐帧核对了唯一帧号、候选数量、同候选满足全部条件和失败帧无遗漏检查。
'''
    (ROOT/'doc/pose_middle_refined_full512_20260922.md').write_text(text,encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
