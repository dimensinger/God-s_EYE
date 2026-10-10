"""Combine saved quality, cumulative coverage and complete timing evidence."""
from collections import Counter
import numpy as np
from .common import RUN,read,write

def main():
    reports={}
    for name in ('LA_SELECT_T','LA_CTRL_ANGLE','LA_GEO'):
        out=RUN/'B4'/name/'timing12';summary=read(out/'summary.json');measurements=read(out/'judged_measurements.json')
        call_maps={label:{(r['repeat'],r['frame_index']):r for r in measurements if r['variant']==label} for label in ('C1',name)}
        deltas=[call_maps[name][key]['elapsed_ms']-call_maps['C1'][key]['elapsed_ms'] for key in call_maps['C1']]
        counts={};stages={}
        for label,mapping in call_maps.items():
            totals=Counter();stage_values={}
            for row in mapping.values():
                result=read(row['output_path']);details=result['proposal_details'];prediction=result['prediction']
                totals.update(prediction.get('work_counts',{}));totals['p3p_calls']+=details.get('p3p_calls',0)
                totals['system_returned_roots']+=details.get('system_returned_roots',0)
                assert details.get('p3p_calls',0)<=4 and details.get('system_returned_roots',0)<=16
                assert prediction.get('work_counts',{}).get('refined_starts',0)<=4
                for key,value in result['stage_ms'].items():stage_values.setdefault(key,[]).append(value)
            counts[label]=dict(totals);stages[label]={k:float(np.mean(v)) for k,v in stage_values.items()}
        reports[name]=dict(timing=summary,paired_mean_added_ms=float(np.mean(deltas)),paired_median_added_ms=float(np.median(deltas)),
            p95_difference_ms=summary['variants'][name]['p95_ms']-summary['variants']['C1']['p95_ms'],
            full_call_counts=counts,mean_stage_ms=stages)
    dev=read(RUN/'B4/LA_CTRL_ANGLE/dev64/summary.json')
    write(RUN/'B4/COMPARISON.json',dict(timing=reports,dev64=dev,
        quality_source=str(RUN/'B2/paired_training_results.json'),B1_source=str(RUN/'B1/LA_SELECT_T/paired_tune64.json'),
        no_combination=True,rounds=3,distinct_timing_inputs=12,holdout192_read=False,
        result='No version has supported overall quality improvement; keep existing baseline unchanged',
        limits=['tune256 used for checkpoint selection','dev64 already known','12 timing frames do not establish population tail latency','T_pose only, not RGB application timing','tune R_work absent']))
    lines=['# B4 质量与时间比较','',
        '三点选择在tune64为21/64，父版24/64；没有进入256帧扩展。普通继续训练在tune256净增2帧，在已知dev64为15/64，父版17/64，新增1帧、丢失3帧。新增几何训练在tune256与父版同为83/256，未超过控制组85/256。没有有效单项组合，也没有采用候选。','',
        'dev64相对固定R_work：15帧严格通过，2帧在允许下降范围内，34帧没有符合框条件的候选，9帧覆盖下降超限，4帧没有可比较参考。后两项允许下降与缺参考均未计为严格成功。tune256仍缺同输入R_work，未重跑全500。','',
        '|比较版本|父版 p95(ms)|新版本 p95(ms)|p95差(ms)|逐次配对平均差(ms)|','|---|---:|---:|---:|---:|']
    for name,row in reports.items():
        values=row['timing']['variants'];lines.append(f"|{name}|{values['C1']['p95_ms']:.2f}|{values[name]['p95_ms']:.2f}|{row['p95_difference_ms']:+.2f}|{row['paired_mean_added_ms']:+.2f}|")
    lines += ['', '原登记12帧，同进程新旧交替3轮，单线程，无训练或判分并行，动态缓存每帧结束清空。12帧的内容与原保存输入逐项一致；实际返回结果逐次绑定判分，重复返回仅复用相同候选的离线判分。完整入口、冷加载、首次调用、各阶段计数、p50/p95/p99/max、超100ms比例、空输出及60/100ms内成功均已保存。', '',
        '这些小幅时间差不能解释为总体长尾保证，也不能把模块时间相加推断完整应用速度。质量没有稳定改善，停止本轮晋升，不因局部时间结果启动额外五轮计时。']
    (RUN/'B4/DECISION.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print({k:(v['p95_difference_ms'],v['paired_mean_added_ms']) for k,v in reports.items()})

if __name__=='__main__':main()
