"""将已冻结哈希对应的外部资源独立归档；存在的文件只验证，绝不覆盖。"""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.yyf_acceptance import check_seal

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--native',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
    base=ROOT/'test/latest_integration/yyf_frozen';check_seal(base)
    archive=ROOT/'data/baselines/yyf7_5_20261022';manifest=json.loads((base/'assets.json').read_text());native=json.loads((base/'native-build.json').read_text())
    tasks=[(a.assets/x['path'],archive/'assets'/x['path'],x['sha256']) for x in manifest['files']]
    tasks += [(ROOT/x['path'],archive/'assets'/x['path'],x['sha256']) for x in manifest.get('repository_files',[])]
    tasks += [(a.native/x['path'],archive/'macos_native'/x['path'],x['library_sha256']) for x in native['libraries']]
    needed=sum(src.stat().st_size for src,dst,h in tasks if not dst.exists())
    if shutil.disk_usage(archive).free < needed+1024**3:raise RuntimeError('Insufficient free space for independent archive')
    rows=[]
    for src,dst,h in tasks:
        if digest(src)!=h:raise ValueError('Source resource differs: '+str(src))
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True)
            created=False
            try:
                with src.open('rb') as inp,dst.open('xb') as out:
                    created=True
                    shutil.copyfileobj(inp,out,8*1024*1024)
            except BaseException:
                if created:dst.unlink(missing_ok=True)
                raise
        if digest(dst)!=h:raise ValueError('Archive resource differs: '+str(dst))
        rows.append(dict(path=str(dst.relative_to(archive)),sha256=h,bytes=dst.stat().st_size))
    video_hash=json.loads((base/'input.json').read_text())['video_sha256']
    assert digest(archive/'input.MOV')==video_hash
    a.receipt.parent.mkdir(parents=True,exist_ok=True)
    with a.receipt.open('x') as f:json.dump(dict(status='PASS',archive=str(archive),files=rows,video_sha256=video_hash),f,indent=2)
    print('Independent resource archive PASS:',len(rows),'files')
if __name__=='__main__':main()
