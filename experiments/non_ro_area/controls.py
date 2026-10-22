"""分离新增颜色与两帧被拒绝带来的影响。"""
from experiments.non_ro_area.run import *
p=ROOT/'output/img2251_test_20261022';out=p/'non_ro_area_experiment';old={int(f.stem.split('_')[0][1:]):pickle.load(open(f,'rb'))['colors_array'] for f in (p/'run_1').glob('f*_data.pkl')};new={int(k):v for k,v in json.loads((out/'observations.json').read_text()).items()};changes=json.loads((out/'changes.json').read_text())
assert len(old)==len(new)==264
for f in old:
 for a,b in zip(old[f],new[f]):
  assert a==b or (a==7 and b in (0,1,2,3))
 assert all(new[f].count(c)<=9 for c in range(6))
assert sum(a!=b for f in old for a,b in zip(old[f],new[f]))==len(changes)
original=json.loads((p/'run_1/search_result.json').read_text());runtime=json.loads((p/'run_1/private_runtime_paths.json').read_text());tables=base.load_transition_tables(Path(runtime['table_dir']));initial=scramble_to_s0(json.loads((p/'input.json').read_text())['scramble']);rejected=json.loads((out/'summary.json').read_text())['rejected_center_layout_frames'];report={}
for name,colors in [('baseline_drop_same_two',{f:c for f,c in old.items() if f not in rejected}),('additions_keep_original_on_conflict',{f:(old[f] if f in rejected else c) for f,c in new.items()})]:
 targets={f:orientations(c) for f,c in sorted(colors.items())};assert all(targets.values());mod.TARGETS=targets
 r=mod.search_observations(initial,0,[base.Observation(f,t[0]) for f,t in targets.items()],tables=tables,config=base.NoiseSearchConfig(**original['config']));c=r['candidates'][0];replay=base.replay_moves(initial,c['path']);assert np.array_equal(replay,c['colors']);report[name]=dict(observations=len(targets),moves=len(c['path']),solved_facelets=int(sum(replay==np.array(CubeStateEngine.solved().get_all_facelets()))),moves_before190=sum(len(t['moves']) for t in c['trace'] if t['frame']<190));(out/f'{name}.json').write_text(json.dumps(r,default=lambda x:x.tolist()));print(name,report[name],flush=True)
(out/'controls.json').write_text(json.dumps(report,indent=2));(out/'validation.json').write_text(json.dumps(dict(original_colors_unchanged=True,only_unknown_to_non_ro=True,capacity_at_most9=True,changed_facelets=len(changes),reference_not_used_for_search=True),indent=2))
