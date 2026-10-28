"""从正式模板确定性构建隔离近距库；已有目录不覆盖。需.venv-video运行。"""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from core.shared.model_resources import worker_environment
os.environ.update(worker_environment())
sys.path.insert(0,str(ROOT/'extensions/video_top16'))
from pose_runtime import PoseRuntime
from tools.pose_speedup_v041.geometry import visible_points,to_camera

def prepare(output):
    output.mkdir(parents=True,exist_ok=False)
    library=output/'near_library';library.mkdir()
    base=ROOT/'models/video_top16/library'
    core=np.load(base/'core.npy');near=core[::9].copy()
    near[:,3]=2+(near[:,3]-5)/15*3
    K=np.array([[1920.,0,8192],[0,1920.,8192],[0,0,1.]])
    xy=np.zeros((len(near),14,2));mask=np.zeros((len(near),14),bool)
    for i,row in enumerate(near):
        q=to_camera(row,[8192.,8192.],K)
        uv,m=visible_points(q,K,[16384,16384])
        xy[i]=np.where(m[:,None],(uv-[8192.,8192.])/1920.,0);mask[i]=m
        if i%4096==0:print(i,len(near),flush=True)
    np.save(library/'core.npy',np.concatenate([core,near]))
    np.save(library/'xy.npy',np.concatenate([np.load(base/'xy.npy'),xy]))
    np.save(library/'mask.npy',np.concatenate([np.load(base/'mask.npy'),mask]))
    runtime=PoseRuntime(2.)
    config=json.loads(runtime.base.context.config.read_text());config['distance_range']=[2.,20.]
    (output/'near_config.json').write_text(json.dumps(config,indent=2))
    print('Set PHASE2_NEAR_ASSETS='+str(output.resolve()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    prepare(p.parse_args().output)
