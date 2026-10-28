"""在首个测试成绩产生前保存固定实验矩阵，再串行使用GPU训练。"""
import argparse
import itertools
import json
from pathlib import Path
import subprocess
import sys

def run(a):
    inputs=json.loads((a.inputs/'inputs.json').read_text())
    if not inputs['complete']:raise ValueError('输入消融数据尚未完成')
    a.output.mkdir(parents=True,exist_ok=False)
    matrix=[dict(arch=arch,split=split,input='full192',seed=seed) for split,arch,seed in itertools.product(['mixed','temporal'],['cnn','residual','query'],[42,123])]
    matrix += [dict(arch='cnn',split=split,input=variant,seed=42) for split,variant in itertools.product(['mixed','temporal'],['full384','crop192'])]
    (a.output/'experiment_plan.json').write_text(json.dumps(dict(epochs=60,split_seed=42,experiments=matrix,
        selection='Choose checkpoint on validation noncenter agreement; all test results reported, no test-based selection.',
        input_variants='Same 225 source frames and identical labels. crop192 is detector-assisted diagnosis.'),indent=2))
    for config in matrix:
        name='_'.join(str(config[k]) for k in ['split','arch','input','seed'])
        command=[sys.executable,'-u','-m','phase2_end2end.ablation','--dataset',str(a.dataset),
                 '--output',str(a.output/name),'--device',a.device,'--inputs',str(a.inputs)]
        for key,value in config.items():command.extend(['--'+key,str(value)])
        subprocess.run(command,check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['dataset','output','inputs']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',default='cpu');run(p.parse_args())
