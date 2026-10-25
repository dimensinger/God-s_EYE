import os,sys,json
from pathlib import Path
from types import SimpleNamespace
D=Path(__file__).resolve().parent;T=D.parent;sys.path[:0]=[str(T/'v3r2_20261024_13p24'),str(T/'validation_20261023/source')]
import numpy as np,cv2
from surface_visibility import prepare,clipped_mask
from core.shared.cube_model import facelet_positions_with_morphology,facelet_outward_normals_with_morphology,facelet_uv_axes_with_morphology,project_facelet_polygon
rng=np.random.default_rng(42);K=np.array([[1000.,0,256],[0,1000.,256],[0,0,1]]);cells=0
for j in range(20):
 obs=SimpleNamespace(rvec=rng.normal(size=3),tvec=np.array([0.,0.,20.]),axis='z',theta1_deg=0.,theta2_deg=0.,image_bgr=np.zeros((512,512,3),np.uint8),cube_mask=np.full((512,512),255,np.uint8));data=prepare(obs,K);p=facelet_positions_with_morphology('z',0,0);n=facelet_outward_normals_with_morphology('z',0,0);uv=facelet_uv_axes_with_morphology('z',0,0);R=data['R'];pc=p@R.T+obs.tvec;cosine=np.sum((n@R.T)*(-pc/np.linalg.norm(pc,axis=1,keepdims=True)),axis=1)
 for i in np.flatnonzero(cosine>.3):
  poly=project_facelet_polygon(p[i],uv[i,0],uv[i,1],obs.rvec,obs.tvec,K);clipped_mask(obs,data,p[i],n[i],poly);cells+=1
 assert data['removed_pixels']==0,(j,data['removed_pixels'])
assert cells>200
result=dict(passed=True,rigid_camera_views=20,rigid_visible_facelet_polygons_unchanged=cells,random_seed=42)
(D/'surface_visibility_tests.json').write_text(json.dumps(result,indent=2));print(result)
