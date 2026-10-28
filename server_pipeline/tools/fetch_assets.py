"""Restore release assets without touching accounts, videos or annotations."""
import argparse,hashlib,json,os,shutil,subprocess,tarfile,tempfile,urllib.request
from pathlib import Path,PurePosixPath
from urllib.parse import urlparse
ROOT=Path(__file__).resolve().parents[1]
REPO='dimensinger/God-s_EYE'

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def github_token(repository=None):
    token=os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    if token:return token
    try:
        q=f'protocol=https\nhost=github.com\npath={repository or REPO}.git\n\n'
        p=subprocess.run(['git','credential','fill'],input=q,text=True,capture_output=True,env=dict(os.environ,GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='Never'),check=True)
        return dict(line.split('=',1) for line in p.stdout.splitlines() if '=' in line)['password']
    except (OSError,KeyError,subprocess.CalledProcessError):
        raise RuntimeError('This private repository requires a Git credential or GH_TOKEN with read access.') from None

class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        result=super().redirect_request(req,fp,code,msg,headers,newurl)
        if result and urlparse(req.full_url).netloc!=urlparse(newurl).netloc:result.remove_header('Authorization')
        return result

def restore_bundle(archive,root,expected):
    root=root.resolve();seen=set()
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            key=PurePosixPath(member.name)
            if not member.isfile() or key.is_absolute() or '..' in key.parts or member.name not in expected or member.name in seen:
                raise ValueError('Unexpected or unsafe archive member: '+member.name)
            seen.add(member.name);row=expected[member.name];target=(root/member.name).resolve()
            if root not in target.parents or member.size!=row['bytes']:raise ValueError('Invalid asset path or size')
            if target.exists():
                if digest(target)==row['sha256']:continue
                raise FileExistsError('Refusing to replace a different existing file: '+str(target))
            target.parent.mkdir(parents=True,exist_ok=True)
            fd,name=tempfile.mkstemp(prefix=target.name+'.',suffix='.tmp',dir=target.parent)
            try:
                with os.fdopen(fd,'wb') as out,tar.extractfile(member) as src:shutil.copyfileobj(src,out)
                temp=Path(name)
                if digest(temp)!=row['sha256']:raise ValueError('Asset content differs from manifest: '+member.name)
                os.chmod(temp,row.get('mode',0o644));os.replace(temp,target)
            finally:
                if Path(name).exists():Path(name).unlink()
    if seen!=set(expected):raise ValueError('Archive is missing expected assets')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--from-directory',type=Path);parser.add_argument('--check-only',action='store_true');parser.add_argument('--root',type=Path,default=ROOT);args=parser.parse_args()
    root=args.root.resolve();manifest=json.loads((ROOT/'manifests/deployment-assets.json').read_text(encoding='utf-8'));rows={r['path']:r for r in manifest['asset_files']}
    if not args.check_only:
        release=None;opener=None;token=None
        for bundle in manifest['bundles']:
            archive=(args.from_directory/bundle['name']) if args.from_directory else root/'.asset-cache'/bundle['name']
            if not archive.exists():
                if args.from_directory:raise FileNotFoundError(archive)
                if release is None:
                    token=github_token();opener=urllib.request.build_opener(SafeRedirect())
                    req=urllib.request.Request(f'https://api.github.com/repos/{REPO}/releases/tags/'+manifest['release_tag'],headers={'Authorization':'Bearer '+token,'User-Agent':'GodsEye-asset-installer','Accept':'application/vnd.github+json'})
                    with opener.open(req,timeout=60) as response:release=json.load(response)
                asset=next((v for v in release['assets'] if v['name']==bundle['name']),None)
                if asset is None:raise RuntimeError('Missing release attachment: '+bundle['name'])
                archive.parent.mkdir(parents=True,exist_ok=True);part=archive.with_suffix(archive.suffix+'.part')
                req=urllib.request.Request(asset['url'],headers={'Authorization':'Bearer '+token,'User-Agent':'GodsEye-asset-installer','Accept':'application/octet-stream'})
                with opener.open(req,timeout=300) as src,part.open('wb') as dst:shutil.copyfileobj(src,dst,4*1024**2)
                if digest(part)!=bundle['sha256']:raise ValueError('Downloaded bundle content differs from manifest')
                os.replace(part,archive)
            if digest(archive)!=bundle['sha256']:raise ValueError('Bundle content differs from manifest: '+str(archive))
            restore_bundle(archive,root,{key:rows[key] for key in bundle['files']});print('Restored',bundle['name'],flush=True)
    errors=[name for name,row in rows.items() if not (root/name).is_file() or digest(root/name)!=row['sha256']]
    if errors:raise RuntimeError('Missing or changed assets: '+', '.join(errors))
    print('Verified',len(rows),'runtime assets; no user data included.')

if __name__=='__main__':main()

