"""Publish current-server assets into the original repository's own release."""
import argparse,concurrent.futures,json,subprocess,sys,urllib.error
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fetch_assets import github_token,ROOT,REPO
from release_api import api,upload

def main():
    p=argparse.ArgumentParser();p.add_argument('--commit',required=True);p.add_argument('--server-host',required=True);p.add_argument('--server-cache',required=True);a=p.parse_args()
    token=github_token();source_token=github_token('IcyDawn/GodsEye_Base');m=json.loads((ROOT/'manifests/deployment-assets.json').read_text(encoding='utf-8'));tag=m['release_tag']
    source=api('IcyDawn/GodsEye_Base',source_token,'/releases/tags/app-baseline-20261028')
    existing=[r for r in api(REPO,token,'/releases') if r['tag_name']==tag]
    if existing:
        release=existing[0]
        if not release['draft']:raise RuntimeError('Release already published; use a new version for changes.')
    else:release=api(REPO,token,'/releases','POST',dict(tag_name=tag,target_commitish=a.commit,name='Server pipeline 0.9 + area100 · 2026-10-28',draft=True,prerelease=False,body='Current deployed GPU solve pipeline in server_pipeline/. Includes native-size decoding, per-frame L192, ROI AFE 5px, fine detector, keypoints, segmentation, independent calibration, top-16 poses, A color model, and beam search. Asset attachments contain only the 93 frozen models/native libraries/lookup tables. Four automatic video regressions reached 54/54. No videos, annotations, account credentials or user projects included. See server_pipeline/README.md for standalone CLI and service deployment.'))
    rid=release['id'];print('Draft release',rid,flush=True)
    def mirror(bundle):
        asset=next(v for v in source['assets'] if v['name']==bundle['name']);assert asset['digest']=='sha256:'+bundle['sha256']
        payload=dict(repo=REPO,token=token,source_token=source_token,source_url=asset['url'],release=rid,directory=a.server_cache,name=bundle['name'],sha256=bundle['sha256'])
        cmd=['ssh','-o','BatchMode=yes',a.server_host,'/home/galaxy/GodsEye/.venv/bin/python '+a.server_cache+'/_mirror_release_worker.py']
        result=subprocess.run(cmd,input=json.dumps(payload),text=True,capture_output=True)
        if result.returncode:raise RuntimeError('Mirror failed for '+bundle['name']+': '+result.stderr[-1500:])
        return json.loads(result.stdout)
    reports=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(mirror,b) for b in m['bundles']]
        futures.append(pool.submit(upload,REPO,token,rid,ROOT/'manifests/deployment-assets.json'))
        for f in concurrent.futures.as_completed(futures):
            v=f.result();reports.append(v);print('Uploaded',v['name'],v['size'],flush=True)
    actual=api(REPO,token,f'/releases/{rid}/assets')
    for v in reports:
        asset=next(x for x in actual if x['name']==v['name']);assert asset['state']=='uploaded' and asset['size']==v['size'] and asset['digest']=='sha256:'+v['sha256']
    release=api(REPO,token,f'/releases/{rid}','PATCH',dict(draft=False));ref=api(REPO,token,'/git/ref/tags/'+tag)['object']
    report=dict(url=release['html_url'],tag=tag,commit=ref['sha'],assets=reports)
    (ROOT/'manifests/published-release.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print('Published',release['html_url'],flush=True)

if __name__=='__main__':main()
