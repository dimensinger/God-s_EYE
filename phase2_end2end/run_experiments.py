"""固定三折实验顺序，测试结果不用于后续调参，最后全数据重训。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

def run(a):
    data=json.loads((a.dataset/'dataset.json').read_text())
    if not data['complete']:raise ValueError('教师数据尚未完成')
    a.output.mkdir(parents=True,exist_ok=False)
    subprocess.run([sys.executable,'-m','phase2_end2end.audit_dataset',str(a.dataset)],check=True)
    videos=sorted({r['video'] for r in data['samples']})
    for video in videos:
        subprocess.run([sys.executable,'-u','-m','phase2_end2end.train','--dataset',str(a.dataset),
                        '--output',str(a.output/f'holdout_{video}'),'--heldout',video,'--epochs',str(a.epochs)],check=True)
    subprocess.run([sys.executable,'-u','-m','phase2_end2end.fit_all','--dataset',str(a.dataset),
                    '--runs',str(a.output),'--output',str(a.output/'all_videos')],check=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=40);run(p.parse_args())
