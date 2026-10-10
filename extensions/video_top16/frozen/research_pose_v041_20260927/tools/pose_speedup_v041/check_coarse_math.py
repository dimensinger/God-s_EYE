import copy
import numpy as np
from .common import WORK,read,write
from .run_distance_ab100 import jsonl
from .refine import input_points,solve_starts,in_distance_domain
from .coarse import wide_assign,prepare

def main():
    base=WORK/'artifacts/pose_speedup_v041/20260927_f1920_pipeline'
    obs=jsonl(WORK/'inputs/size_trial500_d5_20_57mm_f1920/observations.jsonl')
    cfg=read(WORK/'configs/pose_speedup_v041/f1920_coarse.json');cfg0=read(WORK/'configs/pose_speedup_v041/f1920_d5_20.json')
    checks=[]
    for index in (1,261,414):
        saved=read(base/'new_library/B'/f'{index:04d}.json');q=np.asarray(saved['starts'][0]);data,_=input_points(obs[index])
        doubled=copy.deepcopy(data);doubled['xy']*=2;doubled['K'][:2]*=2;doubled['roi']*=2;doubled['image']=[2*v for v in doubled['image']]
        a=wide_assign(q,data,cfg['coarse']);b=wide_assign(q,doubled,cfg['coarse'])
        assert np.isclose(a[0],b[0],atol=1e-10) and np.array_equal(a[1],b[1])
        updated,report=prepare(q,data,cfg)
        assert in_distance_domain(updated,cfg)
        assert np.array_equal(updated[6:],q[6:])
        assert report['final_cost']<=report['initial_cost']+1e-10
        checks.append(dict(frame=index,scale_invariant=True,angles_fixed=True,domain_valid=True,coarse=report))
    saved=read(base/'new_library/B/0001.json')
    repeat=solve_starts(obs[1],[np.asarray(q) for q in saved['starts']],cfg0)
    assert len(repeat['candidates'])==len(saved['prediction']['candidates'])
    for a,b in zip(repeat['candidates'],saved['prediction']['candidates']):
        assert np.allclose(a['rvec']+a['tvec']+[a['theta1_deg'],a['theta2_deg']],b['rvec']+b['tvec']+[b['theta1_deg'],b['theta2_deg']],atol=1e-8,rtol=0)
    write(base/'coarse_math_check.json',dict(checks=checks,disabled_stage_matches_saved_baseline=True))
    print('Coarse scaling/domain/angle checks and disabled-stage replay PASS')
if __name__=='__main__':main()
