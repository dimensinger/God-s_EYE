"""从原视频重新执行检测、姿态、分割、颜色与搜索，并独立重放验证。"""
import json,subprocess,time,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from core.temporal.engine.cube_state import CubeStateEngine
p=ROOT/'output/img2251_test_20261022';out=p/'fresh_blue_guard_cost2';out.parent.mkdir(exist_ok=True);assert not out.exists()
source=json.loads((p/'input.json').read_text());cmd=[str(ROOT/'.venv-latest-mac-main/bin/python'),str(ROOT/'run.py'),'/Users/tcy/Downloads/IMG_2251.MOV','--assets',str(ROOT/'output/latest_original_assets_20261021'),'--pose-python',str(ROOT/'.venv-latest-mac-pose/bin/python'),'--output',str(out),'--scramble',source['scramble'],'--execution','pipeline','--queue-capacity','4','--threads','4','--color-conversion','lut','--experimental-color','blue-guard-ro','--experimental-action-cost','2']
t=time.perf_counter()
with (p/'fresh_blue_guard_cost2.log').open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
report=dict(command=cmd,exit_code=r.returncode,wall_seconds=time.perf_counter()-t,source_video_sha256=source['video_sha256'])
if r.returncode==0:
 result=json.loads((out/'search_result.json').read_text());candidate=result['candidates'][0];engine=CubeStateEngine.solved()
 for move in source['scramble'].split()+candidate['path']:engine.apply_move(move)
 colors=list(engine.get_all_facelets());report.update(solved_facelets=sum(x==y for x,y in zip(colors,CubeStateEngine.solved().get_all_facelets())),replay_matches_returned_colors=colors==candidate['colors'],raw_moves=len(candidate['path']),early_moves=sum(len(t['moves']) for t in candidate['trace'] if t['frame']<190))
 cached=json.loads((p/'color_recovery_blue_prior/cost_2.0.json').read_text())['candidates'][0];report['matches_cached_path']=candidate['path']==cached['path'];report['matches_cached_state']=candidate['colors']==cached['colors']
 rows=[json.loads(x) for x in (out/'frame_timings.jsonl').read_text().splitlines()];old=[json.loads(x) for x in (p/'run_1/frame_timings.jsonl').read_text().splitlines()];report.update(decoded_frames=len(rows),accepted_frames=sum(x['accepted'] for x in rows),frame_identity_matches=len(rows)==len(old) and all((a['frame_id'],a['pts'],a['bgr_sha256'])==(b['frame_id'],b['pts'],b['bgr_sha256']) for a,b in zip(rows,old)))
(p/'fresh_blue_guard_cost2_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
