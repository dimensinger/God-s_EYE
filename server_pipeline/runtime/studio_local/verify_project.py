"""Beam search on an immutable human-reviewed snapshot; independent move replay."""
import os,sys,json,time
from pathlib import Path
reqpath=Path(sys.argv[1]);req=json.loads(reqpath.read_text());root=Path(req['root']);os.environ['GODSEYE_STUDIO_PROJECT']=str(root)
import backend as B
from search_storage import write_search_result
import numpy as np
from dataclasses import fields
from soft_centers import orientation_candidates
from experiment_1024_support import run_fresh_search
if os.environ.get('GODSEYE_SEARCH_DEVICE','cpu')=='cuda':
 from gpu_search import install
 install()
elif os.environ.get('GODSEYE_SEARCH_IMPLEMENTATION','native')=='native':
 from native_expand import install
 install()
from core.temporal.beam_core.noise_tolerant_search import NoiseSearchConfig,load_transition_tables
from core.temporal.engine.cube_state import CubeStateEngine
meta=json.loads((root/'project.json').read_text());review=req['review'];samples={s['id']:s for s in json.loads((root/'samples.json').read_text())};rows=[];started=time.perf_counter()
for f in review['frames']:
 if f.get('dirty') or not f.get('poseConfirmed') or not all(f['approved'].values()) or not f.get('actualResult'):raise ValueError('请先完成全部帧审核；未确认帧号：'+str(f['id']))
 fid=f['id'];job=f['actualResult']['job'];folder=root/f'frames/{fid}/revisions/{job}';selected=int(f.get('selectedCandidate',0));color_path=folder/f'candidate_{selected}/color.json' if selected else folder/'color.json';color=json.loads(color_path.read_text());mapping=np.asarray(color['angle_grid_contract']['source_index_for_normalized_grid']);raw=np.array(['WYGBRO??'.index(f['colors'].get(str(i),'?')) for i in range(54)],np.uint8);raw[raw==6]=7;colors=raw[mapping];candidates=orientation_candidates(colors)
 pose=json.loads((folder/'pose.json').read_text())['result']['prediction']['candidates'][selected];params=pose.get('model_selection',{}).get('parameters',8)
 rows.append(dict(frame_id=fid,timestamp_s=samples[fid]['timestamp_s'],accepted=bool(candidates) and 2*len(f['points'])-params>=2,orientation_candidates=candidates,effective_observation_point_count=len(f['points']),pose_reliability=dict(model_parameters=params)))
if not any(r['accepted'] for r in rows):raise ValueError('没有可参与搜索的观测')
config_data=json.loads(Path(B.cfg['search_config']).read_text());config_data['fps']=meta['fps'];config=NoiseSearchConfig(**{k:v for k,v in config_data.items() if k in {f.name for f in fields(NoiseSearchConfig)}})
B.write(reqpath.parent/'snapshot.json',review);B.write(reqpath.parent/'search_input.json',rows)
def progress(*args,**kwargs):B.write(reqpath.parent/'progress.json',dict(status='running',stage='束搜索',elapsed_seconds=time.perf_counter()-started))
progress();tables=load_transition_tables(Path(B.cfg['table_dir']));result=run_fresh_search(rows,meta['scramble'],0,tables,config,progress);write_search_result(reqpath.parent/'search_result.json',result)
candidate=result['candidates'][0] if result.get('candidates') else None;solved=0
if candidate:
 engine=CubeStateEngine.solved()
 for move in meta['scramble'].split()+candidate['path']:engine.apply_move(move)
 actual=list(engine.get_all_facelets());solved=sum(a==b for a,b in zip(actual,CubeStateEngine.solved().get_all_facelets()))
 if not np.array_equal(actual,candidate['colors']):raise ValueError('搜索结果与独立动作重放不一致')
B.write(reqpath.parent/'progress.json',dict(status='done',stage='检验完成',solved_facelets=solved,total=54,seconds=time.perf_counter()-started,accepted=sum(r['accepted'] for r in rows),message='已还原54/54' if solved==54 else '未完全还原，诊断输入与结果已保存'))
