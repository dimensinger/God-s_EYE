"""缓存后补算原质量检查：原姿态、角度规范化及角点RMS，不改变门限。"""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from core.pipeline.preprocess import corner_rms
p=Path('output/img2251_test_20261022');rows=json.loads((p/'color_recovery_cache_v2/observations.json').read_text());frames={r['frame']:r for r in rows};K=np.array(json.loads((p/'run_1/camera.json').read_text())['K']);out={}
for r in map(json.loads,(p/'run_1/pose_results.jsonl').read_text().splitlines()):
 f=r['frame_id']
 if f not in frames:continue
 c=r['prediction']['prediction']['candidates'][0];angles=r['angle_grid_contract']['signed_theta_deg'];obs=SimpleNamespace(axis='z',rvec=np.array(c['rvec']),tvec=np.array(c['tvec']),theta1_deg=angles[0],theta2_deg=angles[1],corners_2d=np.array([x['xy_full'] for x in r['effective_record']['points'] if x['kind']=='vertex']))
 rms=corner_rms(obs,K);out[f]=dict(corner_rms=rms,pass_geometry=rms is None or rms<25)
(p/'color_recovery_cache_v2/geometry_quality.json').write_text(json.dumps(out));print('pass',sum(x['pass_geometry'] for x in out.values()),'/',len(out))
