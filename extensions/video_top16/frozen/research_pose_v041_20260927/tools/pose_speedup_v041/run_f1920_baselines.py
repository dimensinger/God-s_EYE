"""Sequential fixed-camera phases; quality stages only, no timing claims."""
import json,os,subprocess,sys
import numpy as np
from .common import WORK,RUN,read,write

BASE=WORK/'artifacts/pose_speedup_v041/20260927_f1920_pipeline'
def step(label,command,env):
    write(BASE/'STATUS.json',dict(phase=label,state='running'))
    print('START',label,flush=True)
    with (BASE/f'{label}.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([sys.executable,*command],cwd=WORK,env=env,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        write(BASE/'STATUS.json',dict(phase=label,state='failed',exit_code=result.returncode))
        raise RuntimeError(label)
    print('COMPLETE',label,flush=True)

def main():
    check=read(BASE/'data_check/gt_self_check.json')
    assert check['sample_count']==check['exact_gt_pass']==500 and check['frame_keys_aligned']
    env=dict(os.environ)
    env['POSE_V041_CONFIG']=str(WORK/'configs/pose_speedup_v041/f1920_d5_20.json')
    env['POSE_AB100_DATA']=str(WORK/'inputs/size_trial500_d5_20_57mm_f1920')
    write(BASE/'FROZEN_INPUT.json',dict(dataset=env['POSE_AB100_DATA'],count=500,focal_px=1920,
        side_mm=57,distance_range=[5,20],configuration=read(env['POSE_V041_CONFIG']),gt_check=check))
    step('build_d5_20',['-c',"from tools.pose_speedup_v041.library import build; build('M0_d5_20')"],env)
    lib=RUN/'P2/M0_d5_20';old=RUN/'P2/M0_d5_40'
    grids=np.load(lib/'grids.npz');oldgrids=np.load(old/'grids.npz')
    assert np.array_equal(grids['rotvec'],oldgrids['rotvec']) and np.array_equal(grids['angles'],oldgrids['angles'])
    assert len(grids['distance'])==16 and np.allclose(grids['distance'][[0,-1]],[5,20])
    assert read(lib/'manifest.json')['count']==294912
    write(BASE/'library_check.json',dict(count=294912,orientation_equal=True,angles_equal=True,
        distance_values=grids['distance'].tolist(),old_preserved=str(old)))
    for name,library,mode in [('old_library',old,'both'),('new_library',lib,'all')]:
        env['POSE_AB100_LIBRARY']=str(library);env['POSE_AB100_OUTPUT']=str(BASE/name)
        step(name,['-m','tools.pose_speedup_v041.run_distance_ab100','--workers','4','--mode',mode],env)
        step(name+'_diagnostics',['-m','tools.pose_speedup_v041.analyze_f1920',name],env)
    write(BASE/'STATUS.json',dict(phase='fixed100_baselines',state='complete',next='inspect diagnostics before coarse-stage change'))

if __name__=='__main__':main()
