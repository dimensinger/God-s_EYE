import json
import sys
from pathlib import Path
import numpy as np
import cv2

ROOT=Path('D:/Projects/other/GodsEye')
for path in (ROOT/'handoff_20260910/rubiks-cube-perception',ROOT/'research_pose_v041_20260927',ROOT/'research_pose_v042_20260927',ROOT/'research_pose_v0421_20260927',ROOT/'research_pose_v05_20260927'):
    sys.path.insert(0,str(path))
from tools.pose_speedup_v05.baseline import DATA,LIBRARY,prepare_legacy_config
prepare_legacy_config()
from tools.pose_speedup_v041.geometry import anchors,ray_rotation,to_camera,project,xyz
from geometry_cache import projected_initial

obs=json.loads((DATA/'observations.jsonl').read_text(encoding='utf-8').splitlines()[76]);K=np.asarray(obs['K']);anchor=anchors(obs['observed_rois'][0]['roi'])[0]
core=np.load(LIBRARY/'core.npy',mmap_mode='r')[127381]
xy=np.load(LIBRARY/'xy.npy',mmap_mode='r')[127381];mask=np.load(LIBRARY/'mask.npy',mmap_mode='r')[127381]
q=to_camera(core,anchor,K);direct,depth=project(q,K)
cached,vm,_=projected_initial(xy[None],mask[None],anchor,K,obs['image_size']);cached=cached[0]
Q=ray_rotation(anchor,K);R1=cv2.Rodrigues(q[:3])[0];R2=Q.T@cv2.Rodrigues(core[:3])[0]
errors=np.max(np.abs(direct-cached),axis=-1)
print(json.dumps(dict(frame=76,id=127381,core=core.tolist(),q=q.tolist(),core_rot_norm=float(np.linalg.norm(core[:3])),q_rot_norm=float(np.linalg.norm(q[:3])),Q=Q.tolist(),R_reconstruction_error=float(np.max(np.abs(R1-R2))),depth_min=float(np.min(depth)),direct_uv=direct.tolist(),cached_uv=cached.tolist(),mask=mask.tolist(),errors=errors.tolist(),visible_max_error=float(np.max(errors[mask]))),indent=2))
