"""Portable, lazy loaders for exported additions. No automatic split/augmentation."""
import json
from pathlib import Path
import cv2,numpy as np
import torch
from torch.utils.data import Dataset

class ReviewedDataset(Dataset):
 def __init__(self,root,task,split=None):
  self.root=Path(root);self.task=task;rows=[json.loads(x) for x in (self.root/task/'manifest.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()];self.rows=[r for r in rows if split is None or r['split']==split]
 def __len__(self):return len(self.rows)
 def __getitem__(self,index):
  r=self.rows[index];im=cv2.imread(str(self.root/r['image_path']),cv2.IMREAD_UNCHANGED)
  if im is None:raise FileNotFoundError(r['image_path'])
  if self.task=='color':
   if im.shape!=(64,64,4):raise ValueError('A expects uncomposited RGBA64')
   x=im[:,:,[2,1,0,3]].transpose(2,0,1).copy();return torch.from_numpy(x).float()/255,torch.tensor(r['label'],dtype=torch.long),r
  if self.task=='segmentation':
   mask=cv2.imread(str(self.root/r['mask_path']),0)
   if mask.shape!=im.shape[:2]:raise ValueError('Mask and image differ')
   return torch.from_numpy(im[:,:,::-1].transpose(2,0,1).copy()).float()/255,torch.from_numpy((mask>0).astype(np.float32))[None],r
  if self.task=='keypoints':
   if im.shape[:2]!=(320,320):raise ValueError('neck_mild input must be 320 square crop')
   points=np.asarray(r['points_norm'],np.float32).reshape(-1,2);classes=np.asarray(r['classes'],np.int64)
   heat,offset,valid=point_targets(points,classes,80,2)
   return torch.from_numpy(im[:,:,::-1].transpose(2,0,1).copy()).float()/255,torch.from_numpy(heat),torch.from_numpy(offset),torch.from_numpy(valid),r
  if self.task=='bbox':
   h,w=im.shape[:2];scale=min(192/w,192/h);nw,nh=round(w*scale),round(h*scale);left,top=(192-nw)//2,(192-nh)//2;image=np.full((192,192,3),114,np.uint8);image[top:top+nh,left:left+nw]=cv2.resize(im,(nw,nh));x0,y0,x1,y1=r['bbox_xyxy'];xy=np.array([[((x0+x1)*.5*scale+left)/192,((y0+y1)*.5*scale+top)/192]],np.float32);heat,offset,valid=point_targets(xy,np.array([0]),48,1);size=np.zeros((2,48,48),np.float32);ix,iy=np.floor(xy[0]*48).astype(int);size[:,iy,ix]=[(x1-x0)*scale/192,(y1-y0)*scale/192]
   return torch.from_numpy(image[:,:,::-1].transpose(2,0,1).copy()).float()/255,torch.from_numpy(heat),torch.from_numpy(offset),torch.from_numpy(valid),torch.from_numpy(size),r
  raise ValueError(self.task)

def point_targets(points,classes,grid,nclasses):
 heat=np.zeros((nclasses,grid,grid),np.float32);offset=np.zeros((nclasses*2,grid,grid),np.float32);valid=np.zeros((nclasses,grid,grid),np.float32);yy,xx=np.mgrid[:grid,:grid]
 occupied=set()
 for xy,c in zip(points,classes):
  if not np.all((xy>=0)&(xy<1)):raise ValueError('Point outside crop')
  xy=xy*grid;ix,iy=np.floor(xy).astype(int)
  if (int(c),int(ix),int(iy)) in occupied:raise ValueError('同类点落入同一输出格；请检查重复点或保留为难例')
  occupied.add((int(c),int(ix),int(iy)));heat[c]=np.maximum(heat[c],np.exp(-((xx-ix)**2+(yy-iy)**2)/2));offset[c*2:c*2+2,iy,ix]=xy-[ix,iy];valid[c,iy,ix]=1
 return heat,offset,valid

if __name__=='__main__':
 import sys
 root=Path(sys.argv[1]).resolve();report={}
 for task in ['bbox','keypoints','segmentation','color']:
  ds=ReviewedDataset(root,task);shapes=[]
  # Regenerate machine-local lists after moving/unzipping on Windows or Linux.
  for subset in ['train','val','test','unassigned','all']:
   (root/task/(subset+'.txt')).write_text(''.join(str(root/r['image_path'])+'\n' for r in ds.rows if subset=='all' or r['split']==subset),encoding='utf8')
  if task in ('bbox','segmentation'):(root/task/'data.yaml').write_text('path: '+(root/task).as_posix()+'\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n  0: cube\n',encoding='utf8')
  for i in range(len(ds)):
   tensors=ds[i][:-1]
   if not all(torch.isfinite(t).all() for t in tensors):raise ValueError('Nonfinite tensor')
   if not shapes:shapes=[list(t.shape) for t in tensors]
  report[task]=dict(rows=len(ds),first_tensor_shapes=shapes)
 print(json.dumps(report))
