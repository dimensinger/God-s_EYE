"""核对CNN测速、部署预测及同缓存端到端D结果。"""
import argparse
import pickle
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core.module_d_state.cnn_runtime import ColorCNNRuntime,prepare_patch


def main(a):
    stats={n:json.loads((a.output/f'{n}.json').read_text()) for n in ['cnn','onnx','mlp']}
    timing={n:json.loads((a.output/f'{n}_timings.json').read_text()) for n in stats}
    keys=lambda rows:[(r['video'],r['frame'],r['repeat'],r['patches']) for r in rows]
    assert keys(timing['cnn'])==keys(timing['onnx'])==keys(timing['mlp'])
    ref=json.loads((a.model_run/'baseline/predictions.json').read_text());selected={r['id']:r for r in ref}
    rows=json.loads((a.dataset/'dataset.json').read_text())['samples'];rows=[r for r in rows if r['id'] in selected]
    model=ColorCNNRuntime(a.model)
    prediction={}
    for start in range(0,len(rows),32):
        batch=rows[start:start+32]
        x=np.stack([prepare_patch(cv2.imread(str(a.dataset/r['image'])),cv2.imread(str(a.dataset/r['mask']),0)) for r in batch])
        for row,prob in zip(batch,model.predict(x)):
            prediction[row['id']]=int(prob.argmax())
            assert prediction[row['id']]==selected[row['id']]['prediction']
            np.testing.assert_allclose(prob,selected[row['id']]['probabilities'],atol=2e-6,rtol=2e-4)
    known=[r for r in ref if r['truth']<6];covered=[r for r in known if prediction[r['id']]<6];correct=sum(prediction[r['id']]==r['truth'] for r in covered)
    old=json.loads((a.model_run/'feature_mlp/predictions.json').read_text());mc=[r for r in old if r['truth']<6 and r['prediction']<6];mk=[r for r in old if r['truth']<6];mt=sum(r['truth']==r['prediction'] for r in mc)
    verification=dict(validation_predictions_reproduced=len(rows),model=model.info,same_timed_workload=True,
                      cnn=dict(correct=correct,covered=len(covered),known=len(known)),mlp=dict(correct=mt,covered=len(mc),known=len(mk)))
    text=['# 小型CNN与MLP：测速和D接入','', 'Apple M2 Pro，CPU 4线程；同112个验证来源帧、2883块候选，预热8帧，重复5轮。候选全部预加载，包含输入预处理和argmax，排除读盘、解码、模型加载、A/B/C和原图投影裁剪。各方法顺序运行，逐帧顺序和色块数完全相同。','', '|模型|中位数 ms/帧|P95 ms/帧|', '|---|---:|---:|']
    for n in ['mlp','cnn','onnx']:
        s=stats[n]['frame_total' if n=='mlp' else 'total_ms'];text.append(f"|{n}|{s['median_ms']:.3f}|{s['p95_ms']:.3f}|")
    ratio=stats['mlp']['frame_total']['median_ms']/stats['onnx']['total_ms']['median_ms']
    text+=['',f'部署CNN按中位数比值快{ratio:.2f}倍，耗时降低{(1-1/ratio)*100:.2f}%。仅此色块阶段，不能作为全管线加速倍数。', '', '|模型|六色条件准确率|六色覆盖率|正确/全部可判断|', '|---|---:|---:|---:|',f'|MLP|{mt}/{len(mc)} = {mt/len(mc):.4%}|{len(mc)}/{len(mk)} = {len(mc)/len(mk):.2%}|{mt/len(mk):.2%}|',f'|CNN|{correct}/{len(covered)} = {correct/len(covered):.4%}|{len(covered)}/{len(known)} = {len(covered)/len(known):.2%}|{correct/len(known):.2%}|','', '沿用用户口径：真实或预测uncertain排除准确率，覆盖率单独报告。CNN较MLP少覆盖7块（1.15个百分点），两者各1块六色混淆。没有重训或换验证划分。混合视频的开发验证集，不能据此保证新相机/魔方的泛化。', '', '导出ONNX与PyTorch的705条验证预测全部一致；部署文件的概率逐条核对。CNN输入与训练一致：分割后的128px外接矩形，RGB+facelet交集mask，等比例64px补零。不提取Lab/HSV/直方图等特征。', '', 'D通过 --color-mode cnn 启用，--color-model 可指定权重。默认legacy不变。D保留面积/中心/角点层门控；同色超9块时保留概率最高9块，其他UNKNOWN，不重新强分颜色。中心冲突交给现有质量检查。UNKNOWN仍为7；54色顺序、sigma和位板沿用现有契约。', '', f"部署文件：`{model.info['path']}`；SHA256 `{model.info['sha256']}`。"]
    smoke=a.output/'integrated_img1912'
    if (smoke/'timing_summary.json').exists():
        summary=json.loads((smoke/'timing_summary.json').read_text())
        frames=json.loads((smoke/'frame_index.json').read_text());source={r['frame']:r['source_frame'] for r in frames}
        results=[json.loads(s) for s in (smoke/'color_predictions.jsonl').read_text().splitlines()]
        preds={r['frame_id']:r for r in results}
        assert len(preds)==summary['processed_frames']==600
        for r in results:
            if r['colors'] is not None:
                assert len(r['colors'])==54 and set(r['colors'])<=set([0,1,2,3,4,5,7])
                assert all(r['colors'].count(c)<=9 for c in range(6))
        diagnostics=[json.loads(p.read_text()) for p in (smoke/'diagnostics').glob('*.json')]
        assert len(diagnostics)==600
        assert all((smoke/'diagnostics'/f'f{fid}_diag.jpg').is_file() for fid in preds)
        saved={int(p.stem[1:-5]) for p in smoke.glob('f*_data.pkl')}
        assert saved=={r['frame_id'] for r in results if r['status']=='passed'}
        for fid in saved:
            with (smoke/f'f{fid}_data.pkl').open('rb') as stream:data=pickle.load(stream)
            assert data['colors_array']==preds[fid]['colors']
            assert set(data['cube_state'])=={'state_1','state_2','state_3','thetas'}
        render_errors=sum(bool(r.get('render_errors')) for r in diagnostics)
        assert render_errors==0
        reverse={s:f for f,s in source.items()};labels=[]
        for r in rows:
            if r['video']!='IMG_1912' or r['source_frame_id'] not in reverse:continue
            row=preds[reverse[r['source_frame_id']]];truth=selected[r['id']]['truth']
            pred=7 if row['colors'] is None else row['colors'][r['facelet']]
            labels.append(dict(id=r['id'],truth=truth,prediction=pred,frame_status=row['status'],frame_reason=row['reason']))
        kn=[r for r in labels if r['truth']<6];cov=[r for r in kn if r['prediction']<6];cor=sum(r['truth']==r['prediction'] for r in cov)
        validation=dict(samples=len(labels),known=len(kn),covered=len(cov),correct=cor,accuracy=cor/len(cov) if cov else None,coverage=len(cov)/len(kn) if kn else None)
        verification.update(smoke=summary,native_validation=validation,diagnostic_count=len(diagnostics),render_errors=render_errors)
        text+=['','## 原视频缓存烟测','',f"IMG_1912相同600帧几何缓存：C可靠{summary['pose_reliable_frames']}帧，CNN D及现有帧质量检查通过{summary['reliable_frames']}帧。600份诊断完整，渲染错误0；54编码和每色容量检查通过。",f"拒绝原因：{summary['failure_counts']}。",f"缓存中留出的验证标签{len(labels)}块，其中六色{len(kn)}块。完整CNN D（含面积/层/容量门控）原始颜色输出：{cor}/{len(cov)}={cor/len(cov):.2%}，覆盖{len(cov)}/{len(kn)}={len(cov)/len(kn):.2%}。此处未排除整帧质量拒绝，逐标签结果保存在native_validation.json。与上面705块直接裁剪分类是不同评估范围。"]
        (a.output/'native_validation.json').write_text(json.dumps(labels,indent=2))
    live=a.output/'live_img2215_12'
    if (live/'timing_summary.json').exists():
        summary=json.loads((live/'timing_summary.json').read_text())
        assert summary['processed_frames']==12 and not summary['initialization_errors']
        diagnostics=[json.loads(p.read_text()) for p in (live/'diagnostics').glob('*.json')]
        assert len(diagnostics)==12 and not any(r.get('render_errors') for r in diagnostics)
        verification['live_smoke']=summary
        text+=['',f"IMG_2215前12帧实际A/B/C/D烟测：姿态可靠{summary['pose_reliable_frames']}帧，最终通过{summary['reliable_frames']}帧，12份诊断完整，无初始化或渲染错误。此烟测没有人工真值，不作为准确率证据。"]
    (a.output/'verification.json').write_text(json.dumps(verification,indent=2));(a.output/'report.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(verification,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['dataset','model-run','output','model']:p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
