"""Verify exact deployed code without importing the numerical pipeline."""
import argparse,hashlib,json,subprocess,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',action='store_true');a=p.parse_args()
    m=json.loads((ROOT/'manifests/deployment-assets.json').read_text(encoding='utf-8'));rows=m['source_files']+(m['asset_files'] if a.assets else [])
    for row in rows:
        path=ROOT/row['path']
        if os.name=='nt':path=Path('\\\\?\\'+str(path.resolve()))
        if not path.is_file():raise ValueError('Missing file: '+row['path'])
        with path.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
        if h!=row['sha256']:raise ValueError('Changed deployed baseline file: '+row['path'])
    tracked=subprocess.run(['git','ls-files','-z'],cwd=ROOT,check=True,capture_output=True).stdout.decode('utf-8').split('\0')
    bad=[]
    for name in filter(None,tracked):
        path=Path(name)
        if any(part in ['state','projects','uploads','exports','private','http_cache','drafts','frame_patches'] for part in path.parts) or name.endswith(('.godseye-invite.json','.invite.json')):bad.append(name)
    if bad:raise ValueError('Unexpected user data tracked: '+', '.join(bad))
    print('Verified',len(rows),'deployed files; no user workspaces tracked.')

if __name__=='__main__':main()

