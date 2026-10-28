"""Export immutable server code/assets only; never export user workspaces."""
import argparse,hashlib,json,os,tarfile,platform,sys
from pathlib import Path

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def export(root,out):
    root=root.resolve();out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    texts={'.py','.pyx','.c','.cpp','.h','.hpp','.json','.md','.txt','.yaml','.yml','.toml','.sh','.cfg','.ini','.xml','.service'}
    code=[];assets=[]
    frozen=json.loads((root/'team_service/frozen_manifest.json').read_text())
    for e in frozen:
        assert sha(root/'runtime/studio_local'/e['path'])==e['sha256'],e['path']
    candidates=[]
    candidates.extend(p for p in (root/'team_service').iterdir() if p.is_file() and p.suffix in {'.py','.service'} and not p.name.startswith(('audit_','test_')))
    candidates.append(root/'team_service/frozen_manifest.json')
    candidates.extend(root/'runtime/studio_local'/e['path'] for e in frozen)
    candidates.extend([root/'runtime/studio_local/native_expand_kernel.so',root/'runtime/studio_local/runtime/hlg_exact.npy'])
    for name in ['runtime/test_1023','runtime/color_generalization_20261025']:
        for folder,dirs,files in os.walk(root/name):
            dirs[:]=[d for d in dirs if d not in {'__pycache__','test_videos','.git'}]
            for file in files:
                p=Path(folder)/file
                if p.suffix.lower() not in {'.pyc','.log','.mp4','.mov','.jpg','.png','.jpeg'}:candidates.append(p)
    for p in sorted(set(candidates)):
        assert p.exists() and not p.is_symlink(),str(p)
        rel=p.relative_to(root).as_posix()
        assert not any(x in Path(rel).parts for x in ['state','projects','uploads','exports']),rel
        row=dict(path=rel,bytes=p.stat().st_size,sha256=sha(p),mode=p.stat().st_mode&0o777)
        (code if p.suffix.lower() in texts else assets).append(row)
    with tarfile.open(out/'server-source.tar.gz','w:gz',compresslevel=3) as tar:
        for row in code:tar.add(root/row['path'],arcname=row['path'],recursive=False)
    bundles=[];current=[];size=0
    def flush():
        nonlocal current,size
        if not current:return
        name=f'GodsEye-server-assets-0.9-area100-{len(bundles)+1:02d}.tar.gz'
        with tarfile.open(out/name,'w:gz',compresslevel=2) as tar:
            for row in current:tar.add(root/row['path'],arcname=row['path'],recursive=False)
        bundles.append(dict(name=name,bytes=(out/name).stat().st_size,sha256=sha(out/name),files=[r['path'] for r in current]))
        print(json.dumps(dict(bundle=name,bytes=(out/name).stat().st_size,files=len(current))),flush=True)
        current=[];size=0
    for row in assets:
        if size+row['bytes']>512*1024**2:flush()
        current.append(row);size+=row['bytes']
    flush()
    result=dict(format=1,repository='dimensinger/God-s_EYE',release_tag='server-pipeline-v09-area100-20261028',pipeline_version='0.9',app_policy='0.9-area100',platform=dict(system=platform.system(),machine=platform.machine(),python=platform.python_version()),source_files=code,asset_files=assets,bundles=bundles,excluded=['account credentials','review records','videos','training data','user projects','virtual environments'])
    (out/'deployment-assets.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(source_files=len(code),asset_files=len(assets),bundles=len(bundles),asset_bytes=sum(v['bytes'] for v in assets))),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();export(a.root,a.output)
