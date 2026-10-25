import json,math,time
from pathlib import Path
D=Path(__file__).resolve().parent;start=time.perf_counter();sigma=json.loads((D/'heldout_noise_audit.json').read_text())['sigma_native'];O=D/'pose_refit_heldout';O.mkdir(exist_ok=False);poses={r['frame_id']:r for r in map(json.loads,(D/'pose_refit_camera/poses.jsonl').read_text().splitlines())};changed=[]
with (O/'poses.jsonl').open('w') as out:
 for a in map(json.loads,(D/'pose_refit_camera/audit.jsonl').read_text().splitlines()):
  fid=a['frame'];p=poses[fid];valid=[f for f in a.get('models',[]) if f['valid']]
  if valid:
   n=2*len(p['record']['points']);box=p['record']['roi_xyxy'];roi_sigma=sigma*320/(box[2]-box[0])
   for f in valid:f['bic']=n*f['cost']/roi_sigma**2+f['parameters']*math.log(n)
   best=min(valid,key=lambda f:(f['bic'],f['parameters'],f['cost']));candidate=p['prediction']['candidates'][0]
   if candidate['q']!=best['q']:changed.append(fid)
   candidate.update(q=best['q'],observation_cost=best['cost'],max_point_error_px=best['max_error'],model_selection=best,source='nested_geometry_refit_heldout_noise')
  out.write(json.dumps(p)+'\n')
report=dict(sigma_native=sigma,changed_frames=changed,changed_count=len(changed),seconds=time.perf_counter()-start);(O/'summary.json').write_text(json.dumps(report,indent=2));print(report)
s=(D/'camera_color_control.py').read_text().replace("O=D/'pose_colors_camera'","O=D/'pose_colors_heldout'").replace("D/'pose_refit_camera/poses.jsonl'","D/'pose_refit_heldout/poses.jsonl'")
s=s.replace("base=[json.loads(x) for x in (B/'full_run/frame_timings.jsonl').read_text().splitlines()]", "base=[json.loads(x) for x in (D/'pose_colors_camera/rows.jsonl').read_text().splitlines()];previous_poses=[json.loads(x) for x in (D/'pose_colors_camera/poses.jsonl').read_text().splitlines()];changed=set(json.loads((D/'pose_refit_heldout/summary.json').read_text())['changed_frames'])")
needle="   result=None;contract=None"
s=s.replace(needle,"""   if fid not in changed:
    row=base[fid];count+=bool(row['accepted']);out.write(json.dumps(row)+'\\n');out.flush();poses.write(json.dumps(previous_poses[fid])+'\\n');poses.flush();continue
   result=None;contract=None""")
s=s.replace('original_K=True,complete_available_masks=True','original_K=False,camera_source="rigid_calibration_profile",unchanged_frame_colors_reused=True,complete_available_masks=True')
(D/'heldout_color_control.py').write_text(s)
