"""Automatic benchmark only: never marks predictions as human-approved."""
import os,sys,json,hashlib,time,subprocess
from pathlib import Path
from deployment import ROOT
P=Path(__file__).parent;mode=sys.argv[1];os.environ['GODSEYE_DEVICE']=mode;os.environ.setdefault('GODSEYE_AUTO_SEARCH','1')
name='benchmark_'+mode+'_'+time.strftime('%Y%m%d_%H%M%S');root=P/'projects'/name;root.mkdir(parents=True)
video=ROOT/'test_1023/test_videos/0ecc9b8d566f48d53bc2e21e904dc04c_raw.mp4'
request=dict(root=str(root),video=str(video),video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),name=name,split='unassigned',scramble="R2 B2 R2 D' R2 B2 D' R2 D' R2 U' F' L B' F2 R' B D' F2 L2")
req=root/'request.json';req.write_text(json.dumps(request));start=time.perf_counter()
subprocess.run([sys.executable,str(P/'import_video.py'),str(req)],check=True)
front=time.perf_counter()-start
(root/'frontend_process.json').write_text(json.dumps(dict(seconds=front)))
if os.environ.get('GODSEYE_AUTO_SEARCH')!='1':subprocess.run([sys.executable,str(P/'benchmark_search.py'),str(root)],check=True)
result=dict(project=name,device=mode,frontend_process_seconds=front,total_seconds=time.perf_counter()-start,frontend=json.loads((root/'timings.json').read_text()),search=json.loads((root/'search_summary.json').read_text()))
(root/'benchmark.json').write_text(json.dumps(result,indent=2));(P/'runtime'/('latest_'+mode+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
