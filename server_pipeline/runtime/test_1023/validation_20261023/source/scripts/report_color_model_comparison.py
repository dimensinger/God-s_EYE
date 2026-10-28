"""核对固定80/20实验，输出模型对照和验证错误图。"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from train_color_model_comparison import MODELS,NAMES,prepare,metrics


def main(dataset,output):
    torch.set_num_threads(4);arrays=prepare(dataset,output);rows,train,val,x,f,y=arrays
    reports=[];checks=[]
    for directory in sorted(output.iterdir()):
        if not directory.is_dir() or not (directory/'best.pt').exists():continue
        report=json.loads((directory/'report.json').read_text());ckpt=torch.load(directory/'best.pt',map_location='cpu',weights_only=False)
        model=MODELS[ckpt['model_name']](ckpt['feature_count']);model.load_state_dict(ckpt['state_dict']);model.eval();normalized=(f-ckpt['feature_mean'])/ckpt['feature_std']
        with torch.no_grad():prob=torch.cat([model(x[part],normalized[part]).softmax(1) for part in [val[i:i+128] for i in range(0,len(val),128)]]).numpy()
        actual=metrics(prob,y[val].numpy());assert actual==report['metrics']
        history=json.loads((directory/'history.json').read_text());selected=history[ckpt['selected_epoch']-1]
        assert (selected['known_color_correct_fraction'],selected['accuracy'])==max((h['known_color_correct_fraction'],h['accuracy']) for h in history)
        checks.append(dict(model=directory.name,checkpoint_loaded=True,metrics_reproduced=True,validation_selection_verified=True))
        errors=[dict(id=rows[i]['id'],image=rows[i]['image'],truth=NAMES[int(y[i])],prediction=NAMES[int(prob[j].argmax())],confidence=float(prob[j].max())) for j,i in enumerate(val) if prob[j].argmax()!=int(y[i])]
        errors.sort(key=lambda r:(r['truth']=='uncertain',-r['confidence']))
        color_errors=[r for r in errors if r['truth']!='uncertain' and r['prediction']!='uncertain']
        (directory/'color_errors.json').write_text(json.dumps(color_errors,indent=2))
        (directory/'uncertain_disagreements.json').write_text(json.dumps([r for r in errors if r not in color_errors],indent=2))
        (directory/'errors.json').write_text(json.dumps(errors,indent=2));canvas=np.full((10*128,10*128,3),35,np.uint8)
        for i,r in enumerate(errors[:100]):
            im=cv2.imread(str(dataset/r['image']));scale=min(117/im.shape[1],92/im.shape[0]);im=cv2.resize(im,(max(1,int(im.shape[1]*scale)),max(1,int(im.shape[0]*scale))));a=i%10*128+3;b=i//10*128+3;canvas[b:b+im.shape[0],a:a+im.shape[1]]=im
            cv2.putText(canvas,f"{i} {r['truth']}>{r['prediction']}",(a,b+112),cv2.FONT_HERSHEY_SIMPLEX,.29,(255,255,255),1)
        cv2.imwrite(str(directory/'errors.jpg'),canvas)
        reports.append(report)
    reports.sort(key=lambda r:(r['metrics']['known_color_accuracy'],r['metrics']['known_color_coverage']),reverse=True)
    (output/'summary.json').write_text(json.dumps(reports,indent=2))
    best=reports[0];m=best['metrics'];matrix=np.array(m['confusion']);known=int(matrix[:6].sum());covered=int(matrix[:6,:6].sum());correct=int(matrix[:6,:6].trace())
    text=['# 固定80/20颜色模型对照','',f"训练{len(train)}张，验证{len(val)}张；按来源视频+原帧号分组，同帧不跨集合。",f"按用户更新口径，95%目标只计算真实六色且预测六色样本：{correct}/{covered} = {correct/max(1,covered):.2%}。",f"真实六色共{known}张，输出六色{covered}张，覆盖率{covered/known:.2%}；真实或预测uncertain均不算颜色错误。",'uncertain保留参与训练，其召回率仅供参考。','',
          '|模型|参数量|六色准确率（目标）|六色覆盖率|正确六色/全部真实六色|七类准确率（参考）|uncertain召回率（参考）|红→橙 / 橙→红|',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in reports:
        a=r['metrics'];text.append(f"|{r['model']}|{r['parameter_count']}|{a['known_color_accuracy']:.2%}|{a['known_color_coverage']:.2%}|{a['known_color_correct_fraction']:.2%}|{a['accuracy']:.2%}|{a['per_class_recall'][6]:.2%}|{a['red_as_orange']} / {a['orange_as_red']}|")
    text+=['',f"推荐权重：{best['model']}/best.pt（第{best['selected_epoch']}轮）。",'checkpoint按正确六色占全部真实六色选择，以兼顾识别数量；模型比较按用户指定的条件六色准确率排序，同分时优先覆盖率。','', '|类别|验证数|输出六色数|正确数|条件准确率|','|---|---:|---:|---:|---:|']
    for i,n in enumerate(NAMES[:6]):text.append(f"|{n}|{matrix[i].sum()}|{matrix[i,:6].sum()}|{matrix[i,i]}|{matrix[i,i]/max(1,matrix[i,:6].sum()):.2%}|")
    best_errors=json.loads((output/best['model']/'color_errors.json').read_text())
    text+=['',f"真正的颜色错误共{len(best_errors)}张，见{best['model']}/color_errors.json。",f"![七类标签差异；uncertain相关项不计目标错误]({(output/best['model']/'errors.jpg').resolve()})",'',
           'RGB和目标mask是唯一输入；没有使用来源视频、帧号、贴纸编号或姿态作为模型特征。',
           '特征归一化只使用训练集统计。标签保持用户已确认的数据版本。验证图没有随机增强。',
           '该成绩是同分布开发验证：两段视频同时参与训练和验证，相邻帧仍可能相似。它不能替代此前整视频留出的测试，也不证明跨新相机或新魔方泛化。',
           '多个模型与checkpoint使用这705张图选优，后续需要新增独立视频作最终测试。当前模型尚未接入主管线。']
    (output/'report.md').write_text('\n'.join(text)+'\n')
    (output/'verification.json').write_text(json.dumps(dict(target='correct / ground-truth-known AND predicted-known; true or predicted uncertain excluded',target_met=correct/max(1,covered)>=.95,known_validation_count=known,covered_known_count=covered,correct_known_count=correct,best_model=best['model'],checkpoints=checks,dataset_sha256=hashlib.sha256((dataset/'dataset.json').read_bytes()).hexdigest()),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.dataset,a.output)
