"""内存中同一批验证帧的颜色阶段计时；旧D和torch分进程避开OpenMP冲突。"""
import argparse
import contextlib
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def stats(values):
    values=np.asarray(values,float)
    return dict(count=len(values),median_ms=float(np.median(values)),p95_ms=float(np.percentile(values,95)),mean_ms=float(values.mean()))


def load_groups(dataset,model_run):
    rows=json.loads((dataset/'dataset.json').read_text())['samples'];split=json.loads((model_run/'split.json').read_text());assert hashlib.sha256((dataset/'dataset.json').read_bytes()).hexdigest()==split['dataset_sha256']
    ids=set(split['validation']);keys={(r['video'],r['source_frame_id']) for r in rows if r['id'] in ids};groups=defaultdict(list)
    for line in (dataset/'candidates.jsonl').read_text().splitlines():
        row=json.loads(line);key=(row['video'],row['source_frame_id'])
        if key in keys:groups[key].append(row)
    groups=sorted(groups.items());memory={}
    for _,records in groups:
        for r in records:
            for name,flag in [('candidates',cv2.IMREAD_COLOR),('masks',cv2.IMREAD_GRAYSCALE)]:
                key=str(dataset/r['paths'][name]);array=cv2.imread(key,flag);assert array is not None;memory[key]=array
    return groups,memory


def run_phase(args):
    cv2.setNumThreads(4);groups,memory=load_groups(args.dataset,args.model_run);timings=[];per_patch=[];samples=[];predictions={};warm=groups[:min(8,len(groups))]
    if args.phase=='legacy':
        from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer
        from compare_legacy_color_model import legacy_frame
        synth=BitboardSynthesizer(np.eye(3),color_stats_path=str(ROOT/'test/module_d_state/development/color_analysis/mahal_params.json'))
        def cached_read(path,flags=cv2.IMREAD_COLOR):return memory[str(path)]
        sink=open(os.devnull,'w')
        with patch('cv2.imread',cached_read),contextlib.redirect_stdout(sink):
            for _,records in warm:legacy_frame(args.dataset,records,synth)
            for repeat in range(args.repeats):
                plan=list(groups);random.Random(42+repeat).shuffle(plan)
                for key,records in plan:
                    timing={};start=time.perf_counter_ns();colors=legacy_frame(args.dataset,records,synth,timing);ms=(time.perf_counter_ns()-start)/1e6
                    samples.append(dict(video=key[0],frame=key[1],repeat=repeat,patches=len(records),total_ms=ms,**timing));timings.append(ms);per_patch.append(ms/len(records))
                    if repeat==0:
                        for r in records:predictions[r['id']]=6 if colors[r['facelet']]==7 else int(colors[r['facelet']])
        sink.close()
        reference=json.loads((ROOT/'output/legacy_vs_mlp_dataset_20261013/legacy_predictions.json').read_text());assert all(reference[k]==v for k,v in predictions.items())
    else:
        import torch
        from train_color_model_comparison import MODELS,color_features
        torch.set_num_threads(4);torch.set_num_interop_threads(1)
        checkpoint=torch.load(args.model_run/'feature_mlp/best.pt',map_location='cpu',weights_only=False);model=MODELS['feature_mlp'](checkpoint['feature_count']);model.load_state_dict(checkpoint['state_dict']);model.eval();mean=checkpoint['feature_mean'];std=checkpoint['feature_std']
        def calculate(records):
            features=[];individual=[];start=time.perf_counter_ns()
            for r in records:
                t=time.perf_counter_ns();im=memory[str(args.dataset/r['paths']['candidates'])][:,:,::-1];mask=memory[str(args.dataset/r['paths']['masks'])];features.append(color_features(im,mask));individual.append((time.perf_counter_ns()-t)/1e6)
            f=(torch.from_numpy(np.stack(features))-mean)/std;prepared=time.perf_counter_ns();pred=model(None,f).argmax(1).numpy();end=time.perf_counter_ns()
            return pred,dict(features_ms=(prepared-start)/1e6,inference_ms=(end-prepared)/1e6),individual
        feature_patch=[];single_network=[]
        with torch.inference_mode():
            for _,records in warm:calculate(records)
            for repeat in range(args.repeats):
                plan=list(groups);random.Random(42+repeat).shuffle(plan)
                for key,records in plan:
                    start=time.perf_counter_ns();pred,timing,individual=calculate(records);ms=(time.perf_counter_ns()-start)/1e6
                    samples.append(dict(video=key[0],frame=key[1],repeat=repeat,patches=len(records),total_ms=ms,**timing));timings.append(ms);per_patch.append(ms/len(records));feature_patch.extend(individual)
                    if repeat==0:
                        for r,p in zip(records,pred):predictions[r['id']]=int(p)
            one=torch.zeros(1,checkpoint['feature_count'])
            for _ in range(50):model(None,one).argmax(1)
            for _ in range(1000):
                start=time.perf_counter_ns();model(None,one).argmax(1);single_network.append((time.perf_counter_ns()-start)/1e6)
        reference={r['id']:r['prediction'] for r in json.loads((args.model_run/'feature_mlp/predictions.json').read_text())};assert all(predictions[k]==p for k,p in reference.items())
    report=dict(method=args.phase,frames=len(groups),context_patches=sum(len(r) for _,r in groups),repeats=args.repeats,frame_total=stats(timings),amortized_patch_total=stats(per_patch),predictions_reproduced=True)
    for name in samples[0]:
        if name.endswith('_ms') and name!='total_ms':report[name]=stats([r[name] for r in samples])
    if args.phase=='mlp':report.update(actual_patch_feature=stats(feature_patch),single_patch_network=stats(single_network),cpu_threads=torch.get_num_threads())
    (args.output/f'{args.phase}.json').write_text(json.dumps(report,indent=2));(args.output/f'{args.phase}_timings.json').write_text(json.dumps(samples,indent=2));print(json.dumps(report,indent=2),flush=True)


def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    if args.phase:run_phase(args);return
    env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLCONFIGDIR='/tmp/cube-pool-mpl')
    if not args.report_only:
        for phase in ['legacy','mlp']:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--dataset',str(args.dataset),'--model-run',str(args.model_run),'--output',str(args.output),'--repeats',str(args.repeats),'--phase',phase],env=env,check=True)
    reports={name:json.loads((args.output/f'{name}.json').read_text()) for name in ['legacy','mlp']};a=reports['legacy'];b=reports['mlp'];ratio=a['frame_total']['median_ms']/b['frame_total']['median_ms']
    if args.hardware:hardware=args.hardware
    else:
        try:hardware=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError):hardware=platform.processor() or platform.machine()
    text=['# 旧D与新MLP的计算速度','',f"本机{hardware}，CPU计算，OpenCV/torch计算线程上限4。相同{a['frames']}个验证来源帧，共{a['context_patches']}块候选；预热8帧后重复{a['repeats']}轮。",'每帧使用全部保存候选，包括未标注候选，避免只给旧D不完整的聚类上下文。图像和mask预加载入内存，排除文件解码、读盘、写盘、日志及模型加载；计时无其他模型任务并行。','', '|颜色方法|每帧中位数(ms)|每帧P95(ms)|摊销每块中位数(ms)|摊销每块P95(ms)|','|---|---:|---:|---:|---:|']
    for name,r in reports.items():text.append(f"|{name}|{r['frame_total']['median_ms']:.3f}|{r['frame_total']['p95_ms']:.3f}|{r['amortized_patch_total']['median_ms']:.3f}|{r['amortized_patch_total']['p95_ms']:.3f}|")
    text+=['',f"按每帧中位数比值，旧D耗时/新MLP耗时={ratio:.2f}。",'', '|分项|每帧中位数(ms)|每帧P95(ms)|','|---|---:|---:|']
    for name,key in [('旧D主色采样','sampling_ms'),('旧D聚类/分配/规则','classification_ms'),('新MLP颜色统计特征','features_ms'),('新MLP批量网络及argmax','inference_ms')]:
        r=a[key] if key in a else b[key];text.append(f"|{name}|{r['median_ms']:.3f}|{r['p95_ms']:.3f}|")
    s=b['single_patch_network'];text+=['',f"新MLP单块纯网络及argmax：中位数{s['median_ms']:.4f}ms，P95 {s['p95_ms']:.4f}ms（已提取、已归一化特征，1000次）。",'',
        '分项中位数不能直接相加成为总耗时中位数。摊销每块为每帧耗时除以该帧候选数，不等于旧D可独立逐块运行。',
        '旧方法包含主色提取、跨贴纸聚类、布局/容量匹配、红橙及白色/视角规则；新方法包含345维特征提取、归一化及整帧批量MLP分类。当前MLP未接入完整D，因此新方法不含布局/容量匹配和位板构建。',
        '两者均从已保存的最高128px色块和mask开始，不包含原视频上的投影裁剪、A/B/C及整帧交付检查。旧D是与准确率对照一致的色块回放近似，不是完整原分辨率D计时。',
        '计时前后核对预测：旧D与此前旧方法回放一致，新MLP与705张验证集已有预测一致。所有原始逐帧计时保存在*_timings.json。']
    (args.output/'report.md').write_text('\n'.join(text)+'\n');(args.output/'summary.json').write_text(json.dumps(dict(hardware=hardware,platform=platform.platform(),cpu_threads=4,frame_median_ratio_old_over_new=ratio,reports=reports),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--model-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=5);p.add_argument('--phase',choices=['legacy','mlp']);p.add_argument('--report-only',action='store_true');p.add_argument('--hardware');a=p.parse_args();main(a)
