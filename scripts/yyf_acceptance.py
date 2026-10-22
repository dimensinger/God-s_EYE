"""不可覆盖的 yyf 黄金基准与严格等价检查；参考答案仅用于事后验证。"""
import argparse, hashlib, json, math, shutil, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.benchmark_latest_macos import verify

KEYS=('frame_id','source_frame_id','pts','timestamp_s','status','stop_stage','failure_reason','accepted','pose_executed','empty_locator','empty_keypoints','empty_pose','color_array_snapshot','segmentation_mask','angle_grid_contract')
def readlines(p): return [json.loads(x) for x in p.read_text().splitlines()]
def clean(x):
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items() if 'timing' not in k and not k.endswith(('_seconds','_ms'))}
    if isinstance(x,list): return [clean(v) for v in x]
    return x

def snapshot(run):
    frames=readlines(run/'frame_timings.jsonl'); poses=readlines(run/'pose_results.jsonl')
    assert len(frames)==len(poses)==527
    result=json.loads((run/'search_result.json').read_text())
    source=json.loads((ROOT/'test/latest_integration/yyf7_5_input.json').read_text())
    verification=verify(source,result)
    assert verification['solved_facelets']==54 and verification['normalized_reference_equal'] and verification['replay_matches_returned_colors']
    return dict(frames=[{k:r.get(k) for k in KEYS} for r in frames],
        poses=[clean({k:r.get(k) for k in ('frame_id','record','effective_record','raw_record','angle_grid_contract','pose_reliability')} | {'candidates':(r.get('prediction') or {}).get('prediction',{}).get('candidates')}) for r in poses],
        path=result['candidates'][0]['path'],colors=result['candidates'][0]['colors'], verification=verification)

def compare(a,b,path='root'):
    if type(a)!=type(b): raise AssertionError(path+': type differs')
    if isinstance(a,dict):
        if a.keys()!=b.keys(): raise AssertionError(path+': keys differ')
        for k in a: compare(a[k],b[k],path+'.'+k)
    elif isinstance(a,list):
        if len(a)!=len(b): raise AssertionError(path+': length differs')
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,f'{path}[{i}]')
    elif isinstance(a,float):
        if not math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-9): raise AssertionError(f'{path}: {a} != {b}')
    elif a!=b: raise AssertionError(f'{path}: {a} != {b}')

def check_seal(baseline):
    for name,digest in json.loads((baseline/'seal.json').read_text()).items():
        if hashlib.sha256((baseline/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Frozen baseline modified: '+name)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','compare']);p.add_argument('run',type=Path);p.add_argument('--baseline',type=Path,default=ROOT/'test/latest_integration/yyf_frozen');a=p.parse_args()
    if a.action=='freeze':
        data=snapshot(a.run);a.baseline.mkdir(exist_ok=False)
        archive=ROOT/'data/baselines/yyf7_5_20261022';archive.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(a.run,archive)
        manifest=dict(production_commit='1f22544',historical_recorded_commit='6c6cb80',working_tree_committed_as='c6ba72b', archive=str(archive),files={str(f.relative_to(archive)):hashlib.sha256(f.read_bytes()).hexdigest() for f in archive.rglob('*') if f.is_file()})
        (a.baseline/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        (a.baseline/'expected.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
        for name,path in [('input.json',ROOT/'test/latest_integration/yyf7_5_input.json'),('search.json',ROOT/'extensions/latest/search_defaults.json'),('assets.json',ROOT/'extensions/latest/asset_manifest.json'),('main-requirements.txt',ROOT/'extensions/latest/requirements-macos-main.txt'),('pose-requirements.txt',ROOT/'extensions/latest/requirements-macos-pose.txt')]:shutil.copyfile(path,a.baseline/name)
    else:
        check_seal(a.baseline)
        compare(json.loads((a.baseline/'expected.json').read_text()),snapshot(a.run))
        hashes=a.baseline/'bgr.json'
        if hashes.exists(): compare(json.loads(hashes.read_text()),[r['bgr_sha256'] for r in readlines(a.run/'frame_timings.jsonl')])
        print('PASS: strict parity, 527 frames, reference and 54/54 replay')
if __name__=='__main__':main()
