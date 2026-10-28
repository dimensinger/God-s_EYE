"""同帧、同色块比较CNN与MLP，包含预处理并核对所有验证标签。"""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import cv2
import numpy as np
from benchmark_color_methods import load_groups, stats, ROOT


from core.module_d_state.cnn_runtime import prepare_patch


def run(a):
    cv2.setNumThreads(4)
    groups,memory=load_groups(a.dataset,a.model_run)
    if a.phase=='cnn':
        import torch
        torch.set_num_threads(4);torch.set_num_interop_threads(1)
        from export_color_cnn import export
        model=export(a.model_run/'baseline/best.pt',a.output/'small_color_cnn.onnx')
        def infer(x):
            with torch.inference_mode():return model(torch.from_numpy(x),None).numpy()
    else:
        from core.module_d_state.cnn_runtime import ColorCNNRuntime
        runtime=ColorCNNRuntime(a.output/'small_color_cnn.onnx')
        def infer(x):return runtime.predict(x)
    def calculate(records):
        start=time.perf_counter_ns()
        x=np.stack([prepare_patch(memory[str(a.dataset/r['paths']['candidates'])],memory[str(a.dataset/r['paths']['masks'])]) for r in records])
        mid=time.perf_counter_ns();logits=infer(x);pred=logits.argmax(1);end=time.perf_counter_ns()
        return pred,logits,dict(preprocessing_ms=(mid-start)/1e6,inference_ms=(end-mid)/1e6)
    for _,rows in groups[:8]:calculate(rows)
    timings=[];predictions={};score_map={}
    for repeat in range(a.repeats):
        plan=list(groups);random.Random(42+repeat).shuffle(plan)
        for key,rows in plan:
            start=time.perf_counter_ns();pred,logits,parts=calculate(rows);total=(time.perf_counter_ns()-start)/1e6
            timings.append(dict(video=key[0],frame=key[1],repeat=repeat,patches=len(rows),total_ms=total,**parts))
            if repeat==0:
                for r,p,l in zip(rows,pred,logits):predictions[r['id']]=int(p);score_map[r['id']]=l.tolist()
    ref=json.loads((a.model_run/'baseline/predictions.json').read_text())
    assert all(predictions[r['id']]==r['prediction'] for r in ref)
    known=[r for r in ref if r['truth']<6];covered=[r for r in known if predictions[r['id']]<6];correct=sum(predictions[r['id']]==r['truth'] for r in covered)
    result=dict(method=a.phase,frames=len(groups),context_patches=sum(len(r) for _,r in groups),repeats=a.repeats,predictions_reproduced=len(ref),validation=dict(correct=correct,covered=len(covered),known=len(known),accuracy=correct/len(covered),coverage=len(covered)/len(known)))
    for k in ['total_ms','preprocessing_ms','inference_ms']:result[k]=stats([r[k] for r in timings])
    (a.output/f'{a.phase}.json').write_text(json.dumps(result,indent=2));(a.output/f'{a.phase}_timings.json').write_text(json.dumps(timings,indent=2));(a.output/f'{a.phase}_scores.json').write_text(json.dumps(score_map))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['dataset','model-run','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--repeats',type=int,default=5);p.add_argument('--phase',choices=['cnn','onnx']);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.phase:run(a)
    else:
        env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
        common=['--dataset',str(a.dataset),'--model-run',str(a.model_run),'--output',str(a.output),'--repeats',str(a.repeats)]
        for phase in ['cnn','onnx']:
            subprocess.run([sys.executable,__file__,*common,'--phase',phase],env=env,check=True)
        subprocess.run([sys.executable,str(ROOT/'scripts/benchmark_color_methods.py'),*common,'--phase','mlp'],env=env,check=True)
