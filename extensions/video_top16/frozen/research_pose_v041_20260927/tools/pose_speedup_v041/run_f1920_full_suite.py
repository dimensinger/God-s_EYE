import os
from .common import WORK,read,write
from .run_f1920_baselines import BASE,step
def main():
    env=dict(os.environ);env['POSE_V041_CONFIG']=str(WORK/'configs/pose_speedup_v041/f1920_coarse.json')
    assert len(list((BASE/'coarse_replay/A_proj').glob('*.json')))==100
    assert read(BASE/'full500_entry_check.json')['judge_equivalence']
    step('coarse_diagnostics',['-m','tools.pose_speedup_v041.analyze_f1920','coarse_replay'],env)
    step('full_B',['-m','tools.pose_speedup_v041.full500','--mode','B','--workers','8'],env)
    step('full_C1',['-m','tools.pose_speedup_v041.full500','--mode','C1','--workers','8'],env)
    step('serial_timing20',['-m','tools.pose_speedup_v041.time_f1920_serial'],env)
    summary=read(BASE/'full500/summary.json')
    write(BASE/'STATUS.json',dict(phase='full_suite',state='complete',full500_B_hits=summary['B']['top16'],
        full500_C1_hits=summary['C1']['top16'],quality_above75=summary['B']['top16']>375))
if __name__=='__main__':main()
