"""Same search, consuming immutable frame results in original timestamp order."""
import os,sys,json,time
from pathlib import Path
request=json.loads(Path(sys.argv[1]).read_text());root=Path(request['root'])
os.environ['GODSEYE_STUDIO_PROJECT']=str(root);os.environ['GODSEYE_DEVICE']='cpu'
os.environ.setdefault('OMP_WAIT_POLICY','PASSIVE');os.environ.setdefault('GOMP_SPINCOUNT','0')
import backend as B
import numpy as np
from dataclasses import fields
from soft_centers import orientation_candidates
from experiment_1024_support import run_fresh_search
from core.temporal.beam_core.noise_tolerant_search import NoiseSearchConfig,load_transition_tables
from core.temporal.engine.cube_state import CubeStateEngine
from native_expand import install
from search_storage import write_search_result
install();wait_seconds=0.;loaded=[]
class DeferredRow(dict):
    def __getitem__(self,key):
        global wait_seconds
        if key=='accepted' and 'accepted' not in self:
            tick=time.perf_counter();line=sys.stdin.readline();wait_seconds+=time.perf_counter()-tick
            if not line:raise EOFError('Frame producer stopped before all selected frames arrived')
            item=json.loads(line)
            if item['frame_id']!=dict.__getitem__(self,'frame_id'):raise ValueError('Frame order changed')
            if not item.get('job'):self.update(accepted=False);return False
            folder=root/f"frames/{item['frame_id']}/revisions/{item['job']}"
            color=json.loads((folder/'color.json').read_text());pose=json.loads((folder/'pose.json').read_text())['result']['prediction']['candidates'][0]
            candidates=orientation_candidates(color['colors_array']);parameters=pose.get('model_selection',{}).get('parameters',8)
            supported=2*item['point_count']-parameters>=2
            self.update(accepted=bool(candidates) and supported,orientation_candidates=candidates,effective_observation_point_count=item['point_count'],pose_reliability=dict(model_parameters=parameters),rejection=None if supported else 'too_few_points_for_search')
            loaded.append(dict(self))
        return dict.__getitem__(self,key)
rows=[DeferredRow(frame_id=s['id'],timestamp_s=s['timestamp_s']) for s in request['samples']]
data=json.loads(Path(B.cfg['search_config']).read_text());data['fps']=request['fps']
config=NoiseSearchConfig(**{k:v for k,v in data.items() if k in {f.name for f in fields(NoiseSearchConfig)}})
start=time.perf_counter();tables=load_transition_tables(Path(B.cfg['table_dir']))
def progress(stat):B.write(root/'search_progress.json',dict(wall_seconds=time.perf_counter()-start,**stat))
result=run_fresh_search(rows,request['scramble'],0,tables,config,progress)
candidate=result['candidates'][0];engine=CubeStateEngine.solved()
for move in request['scramble'].split()+candidate['path']:engine.apply_move(move)
actual=np.asarray(engine.get_all_facelets());assert np.array_equal(actual,candidate['colors'])
write_search_result(root/'search_result.json',result);B.write(root/'search_input.json',loaded)
wall=time.perf_counter()-start
summary=dict(seconds=wall,input_wait_seconds=wait_seconds,active_seconds=wall-wait_seconds,accepted=sum(r['accepted'] for r in rows),solved_facelets=int(np.count_nonzero(actual==CubeStateEngine.solved().get_all_facelets())),moves=len(candidate['path']),replay_verified=True,automatic_only=True,streaming=True,device='cpu')
B.write(root/'search_summary.json',summary);print(json.dumps(summary),flush=True)
