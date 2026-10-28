"""Validate exported manual labels, training tensors and portable paths."""
import json,sys,hashlib
from pathlib import Path
import numpy as np,cv2,torch
from dataset_loaders import ReviewedDataset
root=Path(sys.argv[1]).resolve();provenance=json.loads((root/'provenance.json').read_text(encoding='utf-8'));frames={f['id']:f for f in provenance['frames']};report={};seen={}
for task in ['bbox','keypoints','segmentation','color']:
 ds=ReviewedDataset(root,task);ids=set();points=0;differences={};labels={}
 for i,row in enumerate(ds.rows):
  fid=row['frame_id'];ids.add(fid);f=frames[fid];assert not f.get('discarded') and not f.get('dirty') and f.get('poseConfirmed') and all(f['approved'].values())
  assert row['split']==json.loads((root/'export_report.json').read_text(encoding='utf-8'))['split'] and row['video_sha256']==provenance['video_sha256'];assert row.get('review_source')
  item=ds[i];assert all(torch.isfinite(v).all() for v in item[:-1]);im=cv2.imread(str(root/row['image_path']),cv2.IMREAD_UNCHANGED);assert im is not None
  if task=='bbox':
   assert row['bbox_xyxy']==f['bbox'];h,w=im.shape[:2];a,b,c,d=f['bbox'];assert 0<=a<c<=w and 0<=b<d<=h
   label=np.loadtxt(str(root/'bbox/labels'/('%s.txt'%fid)));assert label.shape==(5,);np.testing.assert_allclose(label,[0,(a+c)/2/w,(b+d)/2/h,(c-a)/w,(d-b)/h])
  elif task=='keypoints':
   coords=np.asarray(row['points_norm']).reshape(-1,2);assert len(coords)==len(f['points']);assert np.all((coords>=0)&(coords<1));assert row['classes']==[0 if p['kind']=='center' else 1 for p in f['points']]
   labels_txt=np.loadtxt(str(root/'keypoints/labels'/('%s.txt'%fid))).reshape(-1,5);np.testing.assert_allclose(labels_txt[:,1:3],coords);np.testing.assert_array_equal(labels_txt[:,0],row['classes']);points+=len(coords)
  elif task=='segmentation':
   mask=cv2.imread(str(root/row['mask_path']),0);assert mask.shape==im.shape[:2] and set(np.unique(mask))<={0,255} and np.any(mask)
   values=np.loadtxt(str(root/'segmentation/labels'/('%s.txt'%fid)));assert values[0]==0;xy=values[1:].reshape(-1,2);h,w=mask.shape;re=np.zeros_like(mask);cv2.fillPoly(re,[np.rint(xy*[w,h]).astype(np.int32)],255);diff=int(np.count_nonzero(re!=mask));assert diff==row['polygon_raster_difference_pixels'];differences[str(fid)]=diff
  else:
   assert im.shape==(64,64,4);assert 'WYGBRO?'[row['label']]==f['colors'].get(str(row['raw_slot']),'?');rgba=im[:,:,[2,1,0,3]].transpose(2,0,1);assert hashlib.sha256(rgba.tobytes()).hexdigest()==row['tensor_uint8_sha256'];labels[str(row['label'])]=labels.get(str(row['label']),0)+1
  assert (root/row['image_path']).exists()
 assert ids==set(frames),(task,ids,set(frames));seen[task]=len(ds)
 report[task]=dict(samples=len(ds),frames=sorted(ids),all_tensors_load=True)
 if task=='keypoints':report[task]['points']=points
 if task=='segmentation':report[task]['polygon_pixel_differences']=differences
 if task=='color':report[task]['label_counts']=labels
# Rewrite absolute loader paths for this machine; no source annotation changes.
for task in report:
 ds=ReviewedDataset(root,task)
 for subset in ['train','val','test','unassigned','all']:(root/task/(subset+'.txt')).write_text(''.join(str(root/r['image_path'])+'\n' for r in ds.rows if subset=='all' or r['split']==subset),encoding='utf-8')
 if task in ('bbox','segmentation'):(root/task/'data.yaml').write_text('path: '+(root/task).as_posix()+'\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: cube\n',encoding='utf-8')
report['checks']={'human_labels_match':True,'finite_tensors':True,'local_paths_rebuilt':True,'training_split_only':True,'frame_count':len(frames),'note':'Loader compatibility verified; no model training was performed. Segmentation pixel masks are authoritative.'}
(root/'training_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
