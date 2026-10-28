import os,sys,json,time
from pathlib import Path
root=Path(sys.argv[1]);os.environ['GODSEYE_STUDIO_PROJECT']=str(root)
output=Path(os.environ.get('GODSEYE_SEARCH_OUTPUT',str(root)));output.mkdir(parents=True,exist_ok=True)
import backend as B
from search_storage import write_search_result
import numpy as np
from dataclasses import fields
from soft_centers import orientation_candidates
from experiment_1024_support import run_fresh_search
from core.temporal.beam_core.noise_tolerant_search import NoiseSearchConfig,load_transition_tables
from core.temporal.engine.cube_state import CubeStateEngine
meta=json.loads((root/'project.json').read_text());review=json.loads((root/'review.json').read_text());samples={s['id']:s for s in json.loads((root/'samples.json').read_text())};rows=[]
for f in review['frames']:
 if not f.get('actualResult') or f.get('dirty'):continue
 folder=root/f"frames/{f['id']}/revisions/{f['actualResult']['job']}";color=json.loads((folder/'color.json').read_text());candidates=orientation_candidates(color['colors_array'])
 pose=json.loads((folder/'pose.json').read_text())['result']['prediction']['candidates'][0]
 params=pose.get('model_selection',{}).get('parameters',8)
 supported=2*len(f['points'])-params>=2
 rows.append(dict(frame_id=f['id'],timestamp_s=samples[f['id']]['timestamp_s'],accepted=bool(candidates) and supported,orientation_candidates=candidates,effective_observation_point_count=len(f['points']),pose_reliability=dict(model_parameters=params),rejection=None if supported else 'too_few_points_for_search'))
B.write(output/'search_input.json',rows)
if not any(r['accepted'] for r in rows):raise RuntimeError('No accepted observations; this is a failed run, not a valid speed measurement')
search_device=os.environ.get('GODSEYE_SEARCH_DEVICE','cpu')
if search_device=='cuda':
 from gpu_search import install
 install()
elif os.environ.get('GODSEYE_SEARCH_IMPLEMENTATION','native')=='native':
 from native_expand import install
 install()
data=json.loads(Path(B.cfg['search_config']).read_text());data['fps']=meta['fps'];config=NoiseSearchConfig(**{k:v for k,v in data.items() if k in {f.name for f in fields(NoiseSearchConfig)}})
start=time.perf_counter();tables=load_transition_tables(Path(B.cfg['table_dir']))
def progress(stat):B.write(output/'search_progress.json',dict(wall_seconds=time.perf_counter()-start,**stat))
result=run_fresh_search(rows,meta['scramble'],0,tables,config,progress);write_search_result(output/'search_result.json',result)
candidate=result['candidates'][0];engine=CubeStateEngine.solved()
for move in meta['scramble'].split()+candidate['path']:engine.apply_move(move)
actual=np.asarray(engine.get_all_facelets());solved=int(np.count_nonzero(actual==CubeStateEngine.solved().get_all_facelets()));assert np.array_equal(actual,candidate['colors'])
B.write(output/'search_summary.json',dict(seconds=time.perf_counter()-start,accepted=sum(r['accepted'] for r in rows),solved_facelets=solved,moves=len(candidate['path']),replay_verified=True,automatic_only=True,device=search_device));print(json.dumps(json.loads((output/'search_summary.json').read_text())),flush=True)
