"""固定全视频HSV观测，测试更强动作先验；终态仅事后验证。"""
import json,sys,time
from pathlib import Path
import numpy as np
from experiments.red_orange_ambiguity.run import orientations,mod,base
from core.temporal.beam_core.solver import scramble_to_s0
from core.temporal.engine.cube_state import CubeStateEngine
p=Path('output/img2251_test_20261022');out=p/('color_recovery_blue_prior' if '--blue' in sys.argv else 'color_recovery_action_prior');out.mkdir(exist_ok=False);colors=json.loads((p/('color_recovery_search_all/blue_guard_ro_colors.json' if '--blue' in sys.argv else 'color_recovery_search_all/hsv_ro_colors.json')).read_text());targets={int(f):orientations(c) for f,c in colors.items()};targets={f:t for f,t in targets.items() if t};mod.TARGETS=targets;original=json.loads((p/'run_1/search_result.json').read_text());runtime=json.loads((p/'run_1/private_runtime_paths.json').read_text());tables=base.load_transition_tables(Path(runtime['table_dir']));initial=scramble_to_s0(json.loads((p/'input.json').read_text())['scramble']);report={}
for cost in [2.,3.]:
 cfg=original['config']|{'action_cost':cost};r=mod.search_observations(initial,0,[base.Observation(f,t[0]) for f,t in targets.items()],tables=tables,config=base.NoiseSearchConfig(**cfg));c=r['candidates'][0];state=base.replay_moves(initial,c['path']);assert np.array_equal(state,c['colors']);report[cost]=dict(solved_facelets=int(sum(state==np.array(CubeStateEngine.solved().get_all_facelets()))),raw_moves=len(c['path']),early_moves=[dict(frame=t['frame'],moves=t['moves']) for t in c['trace'] if t['frame']<190 and t['moves']]);(out/f'cost_{cost}.json').write_text(json.dumps(r,default=lambda x:x.tolist()));(out/'summary.json').write_text(json.dumps(report,indent=2));print(cost,report[cost],flush=True)
