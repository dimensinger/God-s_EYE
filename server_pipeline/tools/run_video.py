"""Run one full current-server pipeline, independent of the desktop app."""
import argparse,fcntl,hashlib,json,os,re,subprocess,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'deployment'));from paths import activate

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--video',type=Path,required=True);parser.add_argument('--scramble',required=True);parser.add_argument('--name',default='Command-line solve');args=parser.parse_args()
    video=args.video.resolve()
    if not video.is_file():raise FileNotFoundError(video)
    if not args.scramble.split() or any(not re.fullmatch(r"[URFDLB](?:2|')?",m) for m in args.scramble.split()):raise ValueError('Invalid scramble')
    activate();python=ROOT/'.venv/bin/python'
    if not python.is_file():raise FileNotFoundError('Create the server .venv first; see docs/SERVER_DEPLOYMENT.md')
    subprocess.run([str(python),str(ROOT/'tools/verify_repository.py'),'--assets'],check=True)
    base=ROOT/'runtime/studio_local';worker=ROOT/'runtime/studio_cli';worker.mkdir(exist_ok=True)
    manifest=json.loads((ROOT/'team_service/frozen_manifest.json').read_text())
    for rel in [v['path'] for v in manifest]+['native_expand_kernel.so','runtime/hlg_exact.npy']:
        target=worker/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():os.link(base/rel,target)
    sys.path.insert(0,str(ROOT/'team_service'));from color_area_policy import prepare_backend
    prepare_backend(worker)
    with video.open('rb') as f:video_hash=hashlib.file_digest(f,'sha256').hexdigest()
    project=worker/'projects'/('video_'+video_hash[:12]+'_'+uuid.uuid4().hex[:8]);project.mkdir(parents=True,exist_ok=False);project=project.resolve()
    req=dict(root=str(project),video=str(video),video_sha256=video_hash,source_group=video_hash,name=args.name,split='unassigned',scramble=args.scramble.strip(),automatic_search=True)
    request=project/'request.json';request.write_text(json.dumps(req),encoding='utf-8')
    env=dict(os.environ,GODSEYE_DEVICE='cuda',GODSEYE_SEARCH_DEVICE='cpu',GODSEYE_AUTO_SEARCH='1',GODSEYE_FRAME_WORKERS='8',GODSEYE_THREADS='8',GODSEYE_CPU_LIMIT='16')
    with (ROOT/'runtime/team_compute.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);start=time.perf_counter()
        subprocess.run([str(python),'-u',str(worker/'import_video.py'),str(request)],cwd=worker,env=env,check=True)
        seconds=time.perf_counter()-start
    search=json.loads((project/'search_summary.json').read_text());result=dict(project=str(project),wall_seconds=seconds,search=search)
    (project/'cli_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
