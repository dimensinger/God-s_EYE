"""Rebuild a versioned development set with the audited perspective-facing rule."""
import sys, json, argparse
from .common import RUN, DATA, dump, load, status
from .perspective_generator import corrected_generator_visibility

def main():
    p=argparse.ArgumentParser(); p.add_argument('--count',type=int,default=500)
    p.add_argument('--geometry-seed',type=int,default=2026092305)
    p.add_argument('--error-seed',type=int,default=2026092315)
    a=p.parse_args(); out=RUN/'p0'/('consistent_visibility_%d_v1'%a.count)
    if out.exists(): raise FileExistsError('Refusing to overwrite '+str(out))
    from tools.pose_joint_error import generate_realistic_joint_error_500 as gen
    previous=sys.argv[:]
    status('p0','BUILDING_CORRECTED_DEVELOPMENT_DATA',original_unchanged=True,
           reason='22 frames / 27 retained visibility conflicts',output=str(out))
    try:
        sys.argv=[gen.__file__,'--count',str(a.count),'--geometry-seed',str(a.geometry_seed),
                  '--error-seed',str(a.error_seed),'--out',str(out)]
        with corrected_generator_visibility(): gen.main()
    finally: sys.argv=previous
    cfg=json.loads((out/'config.json').read_text(encoding='utf-8'))
    cfg.update(schema='real3059-joint-error-perspective-visible-v2',
               visibility_rule='normal_camera dot (-point_camera)>1e-8',
               original_reference=str(DATA),solver_unchanged=True)
    dump(out/'config.json',cfg)
    print('CORRECTED_DATA_CREATED',str(out),flush=True)
if __name__=='__main__': main()
