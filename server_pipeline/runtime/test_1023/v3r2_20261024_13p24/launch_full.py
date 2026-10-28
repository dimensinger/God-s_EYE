import os,time,json,subprocess,sys
from pathlib import Path
START=time.perf_counter();W=Path(__file__).resolve().parent;V=W.parent/'validation_20261023';S=V/'source'
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:8])
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','GODSEYE_THREADS']:os.environ[k]='8'
c=json.loads((V/'run_config.json').read_text());out=W/'full_run';cache=W/'run_cache';c.update(camera_K=json.loads((W/'camera_estimate.json').read_text())['K'],video=str(W.parent/'test_videos/0ecc9b8d566f48d53bc2e21e904dc04c_raw.mp4'),generated_output=str(out/'generated'),cache_dir=str(cache),search_config=str(W/'search_config.json'),scramble=(W/'scramble.txt').read_text().strip(),color_model=str(W.parent.parent/'color_training_20261023/delivery/color_A_four_videos_seed42.pt'),threads=8)
cam=json.loads((W/'camera_estimate.json').read_text());n=2*sum(cam['point_counts']);sigma=cam['rms_pixels']*(n/(n-6*len(cam['point_counts'])-1))**.5;c.update(pose_model_selection=True,pose_noise_native_px=sigma)
cfg=json.loads((S/'extensions/latest/search_defaults.json').read_text());cfg.update(beam_width=1024,max_depth=5,fps=json.loads((W/'cache_manifest.json').read_text())['average_rate'],seconds_per_move=5./60.,time_basis='source_pts_seconds');cfg['steps_per_move']=cfg['fps']*cfg['seconds_per_move'];(W/'search_config.json').write_text(json.dumps(cfg,indent=2));(W/'run_config.json').write_text(json.dumps(c,indent=2))
for n in ['yolo','numba','matplotlib']:(cache/n).mkdir(parents=True,exist_ok=True)
os.environ.update(ORT_DISABLE_TELEMETRY='1',YYF_LAYER_MODE='unwrapped',YYF_OFFLINE_ENFORCE='1',YYF_OFFLINE_LOG=str(W/'offline.jsonl'),GODSEYE_OFFLINE_BOOTSTRAP=str(S/'extensions/latest/offline/bootstrap.py'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',PYTHONDONTWRITEBYTECODE='1',YOLO_CONFIG_DIR=str(cache/'yolo'),MPLCONFIGDIR=str(cache/'matplotlib'))
cmd=[sys.executable,'-u','-S',os.environ['GODSEYE_OFFLINE_BOOTSTRAP'],str(W/'run_fresh_formal.py'),'--new-paths',str(W/'run_config.json'),'--output',str(out),'--seg-imgsz','1280']
t=time.perf_counter()
with (W/'run.log').open('w') as log:p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
report=dict(exit_code=p.returncode,pipeline_process_wall_seconds=time.perf_counter()-t,launcher_wall_seconds=time.perf_counter()-START,prior_video_observations_reused=False)
(W/'launch_result.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if p.returncode:print((W/'run.log').read_text()[-6000:],flush=True)
sys.exit(p.returncode)
