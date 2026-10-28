"""汇总预设矩阵与输入修正，不把mixed成绩包装成跨视频准确率。"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from core.pipeline.geometry_cache import write_json


def summarize(a):
    reports={p.parent.name:json.loads(p.read_text()) for p in sorted(a.runs.glob('*/report.json'))}
    if len(reports)!=18:raise ValueError(f'需要18个完成实验，当前{len(reports)}')
    records=json.loads((a.inputs/'inputs.json').read_text())['records']
    records640=json.loads((a.inputs640/'inputs.json').read_text())['records']
    m=lambda r,key='test_metrics':r[key]['noncenter_color_agreement']*100
    lines=['# 第二轮：混合视频帧与架构对照','',
        '结论：混帧确实提高了同视频新帧识别能力；普通与残差CNN已有明显图像依赖，但仍大量过拟合。更复杂的注意力结构没有解决问题，整图分辨率提高也未稳定改善。成绩仍是与教师伪标签的一致率。','',
        '## 相同整图192输入，三种架构','',
        '同一划分种子42；各跑初始化种子42和123。表内为两个初始化的平均非中心格一致率，括号内为范围，不是置信区间。','',
        '| 架构 | 混帧测试 | 时间尾段测试 |','|---|---:|---:|']
    for arch in ['cnn','residual','query']:
        values=[]
        for split in ['mixed','temporal']:
            results=[m(reports[f'{split}_{arch}_full192_{seed}']) for seed in [42,123]]
            values.append(f'{np.mean(results):.2f}% ({min(results):.2f}–{max(results):.2f})')
        lines.append(f'| {arch} | '+ ' | '.join(values)+' |')
    sizes={mode:{k:reports[f'{mode}_cnn_full192_42'][k] for k in ['train','validation','test','guard']} for mode in ['mixed','temporal']}
    lines+=['',f"混帧划分：{sizes['mixed']}；时间划分：{sizes['temporal']}。两种划分的测试照片不同，不能将差值全部归因于时间近邻。时间尾段还可能有更多复原态。",'',
        '## 输入消融（同一个CNN、初始化42）','',
        '| 输入 | 混帧测试 | 时间尾段测试 | 定位失败回退整图 |','|---|---:|---:|---:|']
    for variant,label,fallback in [('full192','整图192','不适用'),('full384','整图384','不适用'),
        ('crop192','裁剪192，定位640',str(sum(r['fallback'] for r in records640.values()))),
        ('crop1280','裁剪192，定位1280',str(sum(r['fallback'] for r in records.values())))]:
        vals=[m(reports[f'{mode}_cnn_{variant}_42']) for mode in ['mixed','temporal']]
        lines.append(f'| {label} | {vals[0]:.2f}% | {vals[1]:.2f}% | {fallback} |')
    extent=np.array([r['cube_extent_at_full192'] for r in records.values() if not r['fallback']])
    lines += ['',f"成功定位样本的魔方在原192输入中的宽高中位数为 {np.median(extent[:,0]):.1f}×{np.median(extent[:,1]):.1f} 像素。分辨率问题真实存在，但这一组实验没有证明只放大输入就能解决映射。裁剪同时改变目标大小、背景和位置分布，不能视为只改变分辨率的单因素实验。",'',
        'crop方案依赖分割定位，因此不计入纯整图端到端模型。最初的640定位诊断漏检被完整保留；1280与edition3教师默认设置一致。', '',
        '## 网络到底用了什么信息','',
        '| 对照 | 混帧，CNN192/42 | 时间尾段，CNN192/42 |','|---|---:|---:|']
    for key,label in [('train_metrics','训练集'),('validation_metrics','验证集'),('test_metrics','原图测试'),
        ('shuffled_input_metrics','测试图像与标签打乱配对'),('black_input_metrics','测试输入换为黑图'),
        ('position_prior_baseline','训练集每格多数颜色'),('nearest_time_baseline','复制同视频最近训练帧'),('nearest_image_baseline','复制RGB最近训练图')]:
        vals=[m(reports[f'{mode}_cnn_full192_42'],key) for mode in ['mixed','temporal']]
        lines.append(f'| {label} | {vals[0]:.2f}% | {vals[1]:.2f}% |')
    for mode in ['mixed','temporal']:
        r=reports[f'{mode}_cnn_full192_42'];lines.append(f"\n{mode}测试帧距同视频最近训练帧的时间差：{r['nearest_training_seconds']} 秒。")
    lines += ['',
        '混帧CNN的图像打乱后明显下降，且优于仅复制近邻，说明它不是完全忽略照片。但训练近100%而测试约一半，明显存在过拟合。对时间尾段，图像打乱影响较小的配置仍可能主要依赖颜色/位置分布；这与陌生视频表现差共同说明空间对应能力不足。', '',
        '## 输出可靠性','',
        '| 实验 | 已知格覆盖率 | 未知格误接受率 | 已接受格颜色一致率 | 整张已知区域全对 |','|---|---:|---:|---:|---:|']
    for name in ['mixed_cnn_full192_42','mixed_residual_full192_42','mixed_cnn_crop1280_42','temporal_cnn_full192_42']:
        r=reports[name]['test_metrics']
        vals=[r[k]*100 for k in ['teacher_known_coverage','unknown_false_acceptance','selective_color_agreement','whole_observed_net_correct']]
        lines.append('| '+name+' | '+' | '.join(f'{v:.2f}%' for v in vals)+' |')
    # 只以验证集选可调用的纯整图checkpoint；保留每个候选的测试成绩。
    candidates=[(name,r) for name,r in reports.items() if r['split']=='mixed' and r['input']!='crop192']
    selected_name,selected=max(candidates,key=lambda item:item[1]['validation_metrics']['noncenter_color_agreement'])
    write_json(a.runs/'selected_full_image.json',dict(name=selected_name,criterion='mixed validation noncenter agreement, not test',
        checkpoint=str((a.runs/selected_name/'best.pt').resolve()),validation_noncenter=selected['validation_metrics']['noncenter_color_agreement'],
        limitation='Within-video exploratory model, not production replacement or new-video validation.'))
    lines += ['', '## 判断与下一步','',
        '1. **支持混帧作为学习能力诊断。** 本轮提升是真实观测，但只能说明见过同一视频其他帧后，能部分识别新帧。保留时间隔离与留视频测试，才能知道能力能否延伸。',
        '2. **小数据和空间对应是主要待解决问题。** 225张照片要求从头学定位、面身份、面内方向、遮挡和颜色。人脑没有显式算PnP，但具有几何知识；端到端网络并不会自动拥有这些先验。',
        '3. **先做空间辅助监督，再追求更大网络。** 可利用已有教师输出投影格子位置，给网络增加54格位置/可见度辅助头；推理仍只输入RGB。同时比较预训练视觉编码器。',
        '4. **补真实监督核验。** 教师UNKNOWN包含遮挡、分割失败、几何支持不足和颜色弃权，不是纯可见性。应单独核验标签方向/颜色，并用明确可见性监督校准接受度。当前不能排除教师误标。',
        '5. **扩大有效状态和视角，而非只堆相邻帧。** 当前只有三个短视频，模型易记住背景与状态分布；多相机、多打乱、多持握的数据更有信息。', '',
        f"按混帧验证集选出的纯整图候选是 `{selected_name}`；这只是供继续实验的检查点，没有替换主管线。", '',
        '实验目录：`output/phase2_ablation_20261019/`。每次训练保存权重、完整划分、训练曲线、逐格预测、黑图/打乱图/近邻对照和预测展开图。输入派生目录保存源帧匹配及像素摘要。',
        '', '[方法、网络参考与复现命令](ABLATION_PROTOCOL.md)。7项契约/架构/划分测试通过。18次实验均完成；两个种子只有初始化不同，不能充当独立数据集或严谨显著性检验。']
    a.report.write_text('\n'.join(lines)+'\n')
    print(selected_name)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['runs','inputs','inputs640','report']:p.add_argument('--'+key,type=Path,required=True)
    summarize(p.parse_args())
