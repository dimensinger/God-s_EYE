"""在已确认的色块上回放旧D颜色阶段，与固定MLP权重对照。"""
import argparse
import contextlib
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
import time
import subprocess

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
NAMES=['white','yellow','green','blue','red','orange','uncertain']


def legacy_frame(root,records,synth,timing=None):
    """整帧候选组成图集，保持真实facelet索引和逐帧上下文。"""
    from core.module_d_state.bitboard_synthesizer import get_lab_image,sample_facelet_masked,global_color_assignment
    started=time.perf_counter()
    atlas=np.zeros((6*132,9*132,3),np.uint8);labs=np.zeros((54,3),np.float32);raw=labs.copy();valid=np.zeros(54,bool);confidence=np.zeros(54,np.float32);pixels=[None]*54;cos=np.zeros(54)
    for r in records:
        i=r['facelet'];im=cv2.imread(str(root/r['paths']['candidates']));mask=cv2.imread(str(root/r['paths']['masks']),0)
        h,w=im.shape[:2];x,y=(i%9)*132+2,(i//9)*132+2;atlas[y:y+h,x:x+w]=im
        bbox=r['bbox'];poly=(np.array(r['polygon'],float)-np.array(bbox[:2]))*np.array([w/bbox[2],h/bbox[3]])
        lab,conf,px,mean=sample_facelet_masked(im,get_lab_image(im),poly,mask,mahal_stats=synth.mahal_stats)
        cos[i]=r['view_cosine']
        if conf<=.01:continue
        labs[i]=lab;raw[i]=mean;confidence[i]=conf;valid[i]=True;pixels[i]=px+np.array([y,x])
    sampled=time.perf_counter()
    colors,_,_,_=global_color_assignment(labs,valid,confidence,mahal_stats=synth.mahal_stats)
    colors=synth._refine_red_orange(colors,pixels,atlas,valid,labs)
    for i,c in enumerate(colors):
        if c in [4,5] and cos[i]<.5 or c==0 and cos[i]<.3:colors[i]=7;valid[i]=False
        if colors[i]==0 and valid[i] and (abs(labs[i,1])>12 or abs(labs[i,2])>12 or abs(raw[i,1])>12 or abs(raw[i,2])>12):colors[i]=7;valid[i]=False
    if timing is not None:timing.update(sampling_ms=(sampled-started)*1000,classification_ms=(time.perf_counter()-sampled)*1000)
    return colors


def evaluate(rows,old,new):
    truth=np.array([NAMES.index(r['label']) for r in rows]);ids=[r['id'] for r in rows];a=np.array([old[k] for k in ids]);b=np.array([new[k] for k in ids])
    known=truth<6
    paired=dict(total_known=int(known.sum()),old_abstain_new_correct=int(((a==6)&(b==truth)&known).sum()),old_wrong_new_correct=int(((a<6)&(a!=truth)&(b==truth)&known).sum()),old_correct_new_wrong=int(((a==truth)&(b<6)&(b!=truth)&known).sum()),both_color_output_count=int((known&(a<6)&(b<6)).sum()))
    shared=known&(a<6)&(b<6)
    paired['old_accuracy_on_joint_outputs']=float(np.mean(a[shared]==truth[shared])) if shared.any() else None
    paired['new_accuracy_on_joint_outputs']=float(np.mean(b[shared]==truth[shared])) if shared.any() else None
    return dict(legacy_crop_replay=metrics(np.eye(7)[a],truth),feature_mlp=metrics(np.eye(7)[b],truth),paired=paired)


def legacy_run(dataset,model_run,output):
    from core.module_d_state.bitboard_synthesizer import BitboardSynthesizer
    output.mkdir(parents=True,exist_ok=True);rows=json.loads((dataset/'dataset.json').read_text())['samples'];groups=defaultdict(list);framekeys={(r['video'],r['source_frame_id']) for r in rows}
    for line in (dataset/'candidates.jsonl').read_text().splitlines():
        r=json.loads(line);key=(r['video'],r['source_frame_id'])
        if key in framekeys:groups[key].append(r)
    stats=ROOT/'test/module_d_state/development/color_analysis/mahal_params.json';synth=BitboardSynthesizer(np.eye(3),color_stats_path=str(stats));old={};start=time.perf_counter()
    with (output/'legacy_trace.log').open('w') as trace,contextlib.redirect_stdout(trace):
        for key,records in groups.items():
            colors=legacy_frame(dataset,records,synth)
            for r in records:old[r['id']]=6 if colors[r['facelet']]==7 else colors[r['facelet']]
    print('legacy done',len(groups),time.perf_counter()-start,flush=True)
    (output/'legacy_predictions.json').write_text(json.dumps(old))
    (output/'legacy_context.json').write_text(json.dumps(dict(frame_count=len(groups),context_candidates=sum(map(len,groups.values())),seconds=time.perf_counter()-start),indent=2))
    # 对完整缓存中的验证样本，直接调用未经改动的生产D。
    from core.pipeline.geometry_cache import GeometryCache
    from core.shared.video_reader import VideoReader
    cache=GeometryCache(ROOT/'output/img1912_color_pool_20261012/geometry_stage/geometry',ROOT/'test_Vedio/IMG_1912.MOV')
    valset=set(json.loads((model_run/'split.json').read_text())['validation']);wanted={r['source_frame_id'] for r in rows if r['video']=='IMG_1912' and r['id'] in valset}
    selected={r['observation']['frame_id'] for r in cache.records() if r['status']=='passed' and r['observation']['source_frame_id'] in wanted}
    synth=BitboardSynthesizer(np.asarray(cache.manifest['K']),color_stats_path=str(stats));native={}
    with (output/'legacy_native_trace.log').open('w') as trace,contextlib.redirect_stdout(trace):
        for obs,_ in cache.decode(str(ROOT/'test_Vedio/IMG_1912.MOV'),VideoReader,selected):
            synth.process(obs)
            for i,c in enumerate(obs.colors_array):native[f'IMG_1912_f{obs.source_frame_id:06d}_s{i:02d}']=6 if c==7 else c
    (output/'legacy_native_validation_predictions.json').write_text(json.dumps(native));print('native validation done',len(selected),flush=True)


def main(dataset,model_run,output):
    global metrics
    if not (output/'legacy_native_validation_predictions.json').exists():
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--dataset',str(dataset),'--model-run',str(model_run),'--output',str(output),'--legacy-only'],check=True)
    import torch
    from train_color_model_comparison import MODELS,PatchDataset,color_features,metrics
    rows=json.loads((dataset/'dataset.json').read_text())['samples'];old=json.loads((output/'legacy_predictions.json').read_text());start=time.perf_counter()
    stats=ROOT/'test/module_d_state/development/color_analysis/mahal_params.json'
    ckpt=torch.load(model_run/'feature_mlp/best.pt',map_location='cpu',weights_only=False);model=MODELS['feature_mlp'](ckpt['feature_count']);model.load_state_dict(ckpt['state_dict']);model.eval();torch.set_num_threads(4)
    ds=PatchDataset(dataset,rows);features=[];images=[]
    for i,r in enumerate(rows):
        image=cv2.imread(str(dataset/r['image']))[:,:,::-1].copy();mask=cv2.imread(str(dataset/r['mask']),0);features.append(color_features(image,mask));images.append(ds[i][0])
    f=(torch.tensor(np.stack(features))-ckpt['feature_mean'])/ckpt['feature_std'];x=torch.stack(images)
    with torch.no_grad():pred=torch.cat([model(x[i:i+128],f[i:i+128]).argmax(1) for i in range(0,len(rows),128)]).numpy()
    new={r['id']:int(p) for r,p in zip(rows,pred)}
    split=json.loads((model_run/'split.json').read_text());assert hashlib.sha256((dataset/'dataset.json').read_bytes()).hexdigest()==split['dataset_sha256'];valset=set(split['validation']);validation=[r for r in rows if r['id'] in valset]
    previous={r['id']:r['prediction'] for r in json.loads((model_run/'feature_mlp/predictions.json').read_text())};assert all(new[k]==p for k,p in previous.items())
    results=dict(validation=evaluate(validation,old,new),all_samples=evaluate(rows,old,new))
    native=json.loads((output/'legacy_native_validation_predictions.json').read_text());native_rows=[r for r in validation if r['id'] in native]
    results['native_validation_subset']=evaluate(native_rows,native,new)
    results['native_validation_subset']['legacy_production_D']=results['native_validation_subset'].pop('legacy_crop_replay')
    (output/'report.json').write_text(json.dumps(results,indent=2))
    differences=[]
    with (output/'predictions.jsonl').open('w') as stream:
        for r in rows:
            d=dict(id=r['id'],label=r['label'],truth=NAMES.index(r['label']),legacy=old[r['id']],new=new[r['id']],validation=r['id'] in valset,image=r['image']);stream.write(json.dumps(d)+'\n')
            if d['validation'] and d['truth']<6 and d['legacy']!=d['new']:differences.append(d)
    differences.sort(key=lambda d:(d['new']!=d['truth'],d['legacy']==6,d['truth'],d['id']))
    # 匿名色块索引可映射回全量逐样本结果。
    for offset in range(0,len(differences),80):
        part=differences[offset:offset+80];canvas=np.full((((len(part)+7)//8)*150,8*180,3),30,np.uint8)
        for i,d in enumerate(part):
            im=cv2.imread(str(dataset/d['image']));scale=min(168/im.shape[1],100/im.shape[0]);im=cv2.resize(im,(max(1,int(im.shape[1]*scale)),max(1,int(im.shape[0]*scale))));xx=i%8*180+4;yy=i//8*150+3;canvas[yy:yy+im.shape[0],xx:xx+im.shape[1]]=im
            cv2.putText(canvas,f"{offset+i+1} GT {NAMES[d['truth']]}",(xx,yy+119),cv2.FONT_HERSHEY_SIMPLEX,.36,(240,240,240),1)
            cv2.putText(canvas,f"old {NAMES[d['legacy']]} / new {NAMES[d['new']]}",(xx,yy+140),cv2.FONT_HERSHEY_SIMPLEX,.31,(130,240,130),1)
        cv2.imwrite(str(output/f'differences_{offset//80:02d}.jpg'),canvas)
    (output/'differences.json').write_text(json.dumps(differences,indent=2))
    text=['# 旧D与新MLP：已确认色块对照','',f'主结果：固定验证集{len(validation)}张，其中真实六色608张。uncertain真值和预测不计颜色错误，覆盖率单独报告。','', '|集合|方法|六色条件准确率|六色覆盖率|正确/全部六色|红→橙 / 橙→红|','|---|---|---:|---:|---:|---:|']
    for setname,rs in results.items():
        for name in [('legacy_production_D' if 'legacy_production_D' in rs else 'legacy_crop_replay'),'feature_mlp']:
            m=rs[name];text.append(f"|{setname}|{name}|{m['known_color_accuracy']:.2%}|{m['known_color_coverage']:.2%}|{m['known_color_correct_fraction']:.2%}|{m['red_as_orange']} / {m['orange_as_red']}|")
    p=results['validation']['paired'];text+=['',f"旧方法弃权、新模型正确：{p['old_abstain_new_correct']}张；旧方法分错、新模型正确：{p['old_wrong_new_correct']}张；旧方法正确、新模型分错：{p['old_correct_new_wrong']}张。",f"双方均输出六色的{p['both_color_output_count']}张中，旧方法准确率{p['old_accuracy_on_joint_outputs']:.2%}，新模型{p['new_accuracy_on_joint_outputs']:.2%}。",'', '## 比较范围','',
        f'native_validation_subset包含{len(native_rows)}个验证样本：旧D直接消费原始解码帧、完整几何与分割缓存，调用未经改动的BitboardSynthesizer.process。这是旧D生产结果；该子集只来自IMG_1912，须在相同子集内比较。',
        '旧方法调用生产D的主色提取、逐帧六类聚类、中心布局、九块容量匹配、红橙复核及白色/视角过滤。每帧使用所有保存候选，包含未标注候选；标签只用于评价，不用于聚类。',
        '共享输入为已保存的最高128px RGB和目标mask。候选未保存完整原始pose、原始cube bbox与层角点覆盖信息，因此未复现整帧bbox比例门控及无角点层过滤；下采样也会改变1px腐蚀效果。候选只保存cos>0.05的贴纸。结果属于色块级旧D回放近似，不是原视频完整A/B/C/D端到端成绩。',
        '新模型为既定MLP权重，未重训；旧统计参数/阈值未针对这批标签调整。全3500张包含新模型训练样本，只能作材料检查，主结论取705张验证集。验证集此前用于模型选优，不是新增独立测试集。',
        '编码6仅用于报告uncertain列；主管线UNKNOWN仍为7。逐样本差异见differences.json及differences_XX.jpg。']
    if differences:text+=['',f"![验证集差异示例]({(output/'differences_00.jpg').resolve()})"]
    (output/'report.md').write_text('\n'.join(text)+'\n');(output/'provenance.json').write_text(json.dumps(dict(dataset_sha256=hashlib.sha256((dataset/'dataset.json').read_bytes()).hexdigest(),legacy_stats=str(stats),legacy_stats_sha256=hashlib.sha256(stats.read_bytes()).hexdigest(),checkpoint_sha256=hashlib.sha256((model_run/'feature_mlp/best.pt').read_bytes()).hexdigest(),validation_predictions_reproduced=True,legacy_context=json.loads((output/'legacy_context.json').read_text()),native_validation_count=len(native_rows),native_known_count=results['native_validation_subset']['paired']['total_known']),indent=2))
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--model-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--legacy-only',action='store_true');a=p.parse_args();(legacy_run if a.legacy_only else main)(a.dataset,a.model_run,a.output)
