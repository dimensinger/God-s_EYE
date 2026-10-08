"""Observation-only four-call P3P proposal from the frozen C0 point-set model."""
from __future__ import annotations

import hashlib
import itertools
import time
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from tools.pose_mixed_joint.geometry_adapter import geometry
from .phase04_data import encode_observation
from .phase04_train import SetProposal


class ProposalIndex:
    def __init__(self,checkpoint,width=64):
        torch.set_num_threads(1)
        self.net=SetProposal(width,4)
        self.net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        self.net.eval()
        self.last_details={}

    @staticmethod
    def assignments(logits,x,mask):
        count=int(mask.sum())
        logits=logits[:count].copy()
        for i in range(count):
            if x[i,5]>.5:logits[i,8:14]=-1e4
            else:logits[i,:8]=-1e4
        likelihood=F.softmax(torch.from_numpy(logits),dim=-1).numpy()
        cost=np.full((count,14+count),1e4,float)
        cost[:,:14]=-np.log(np.maximum(likelihood[:,:14],1e-12))
        for i in range(count):cost[i,14+i]=-np.log(max(likelihood[i,14],1e-12))
        rows,cols=linear_sum_assignment(cost)
        return [(int(i),int(j),float(likelihood[i,j])) for i,j in zip(rows,cols) if j<14]

    @staticmethod
    def triple(matches,xyz,xy):
        best=None
        # The eight strongest unique assignments bound CPU work before P3P.
        choices=sorted(matches,key=lambda item:item[2],reverse=True)[:8]
        for group in itertools.combinations(choices,3):
            image=np.asarray([xy[i] for i,_,_ in group])
            object_points=np.asarray([xyz[j] for _,j,_ in group])
            a,b=image[1]-image[0],image[2]-image[0]
            image_area=abs(a[0]*b[1]-a[1]*b[0])/2
            object_area=np.linalg.norm(np.cross(object_points[1]-object_points[0],
                                                object_points[2]-object_points[0]))/2
            if image_area<4. or object_area<1e-4:continue
            confidence=np.prod([max(p,1e-9) for _,_,p in group])**(1/3)
            score=confidence*np.sqrt(image_area)*np.sqrt(object_area)
            if best is None or score>best[0]:best=(score,group)
        return None if best is None else best[1]

    @staticmethod
    def cheap_score(q,xyz,matches,xy,K):
        R=cv2.Rodrigues(q[:3])[0]
        camera=xyz@R.T+q[3:6]
        if np.min(camera[:,2])<=1e-5:return float('inf')
        projected,_=cv2.projectPoints(xyz,q[:3],q[3:6],K,None)
        projected=projected.reshape(-1,2)
        distances=np.asarray([np.linalg.norm(projected[j]-xy[i]) for i,j,_ in matches])
        weights=np.asarray([max(p,.01) for _,_,p in matches])
        # Saturate the error so one wrongly associated point cannot bury a root.
        return float(np.average(np.minimum(distances,20.),weights=weights)+
                     .1*np.median(distances))

    def propose(self,record,top=4):
        t0=time.perf_counter()
        boxes=record.get('observed_rois',[])
        if len(boxes)!=1:
            self.last_details=dict(status='UNSUPPORTED_ROI_COUNT',p3p_calls=0,raw_roots=0)
            return []
        x,mask,used,truncated=encode_observation(record)
        count=int(mask.sum())
        if count<3:
            self.last_details=dict(status='TOO_FEW_POINTS',points=count,p3p_calls=0,raw_roots=0)
            return []
        with torch.no_grad():
            logits,angle=self.net(torch.from_numpy(x[None]),torch.from_numpy(mask[None]))
        network_ms=(time.perf_counter()-t0)*1000
        logits=logits[0].numpy();angle=angle[0].numpy()
        xy=np.asarray([*([p['xy_full'] for p in boxes[0]['points']['vertex']]),
                       *([p['xy_full'] for p in boxes[0]['points']['center']])],float)[:count]
        K=np.asarray(record['K'],float)
        raw=[];details=[];calls=0;system_roots=0
        for group in range(4):
            angles=np.arctan2(angle[group,:,0],angle[group,:,1])/4
            xyz=np.concatenate((geometry().get_dynamic_corners('z',*np.degrees(angles)),
                                geometry().CENTERS_3D),axis=0)
            matches=self.assignments(logits[:,group,:],x,mask)
            chosen=self.triple(matches,xyz,xy)
            item=dict(group=group,matches=len(matches),angles_deg=np.degrees(angles).tolist())
            if chosen is None:
                item['reason']='NO_NONDEGENERATE_TRIPLE';details.append(item);continue
            calls+=1
            object_points=np.asarray([xyz[j] for _,j,_ in chosen],np.float64)
            image_points=np.asarray([xy[i] for i,_,_ in chosen],np.float64)
            try:
                n,rvecs,tvecs=cv2.solveP3P(object_points,image_points,K,None,flags=cv2.SOLVEPNP_P3P)
            except cv2.error:
                n=0;rvecs=[];tvecs=[]
            item.update(triple=[(i,j) for i,j,_ in chosen],roots=int(n));details.append(item)
            system_roots+=int(n)
            for rvec,tvec in zip(rvecs,tvecs):
                q=np.r_[np.asarray(rvec).reshape(3),np.asarray(tvec).reshape(3),angles]
                score=self.cheap_score(q,xyz,matches,xy,K)
                if np.isfinite(score):raw.append((score,q,group))
        raw.sort(key=lambda row:row[0])
        kept=[];duplicates=0
        for score,q,group in raw[:16]:
            if any(np.linalg.norm(q[:6]-old[1][:6])<.015 and
                   np.linalg.norm(q[6:]-old[1][6:])<.02 for old in kept):
                duplicates+=1;continue
            kept.append((score,q,group))
            if len(kept)>=min(top,4):break
        self.last_details=dict(status='OK' if kept else 'NO_VALID_ROOT',points=count,
                               truncated_points=truncated,network_ms=network_ms,
                               p3p_calls=calls,system_returned_roots=system_roots,
                               legal_roots_after_cheap_check=len(raw),
                               deduplicated_selected_starts=len(kept),
                               raw_roots=len(raw),duplicates=duplicates,
                               groups=details,total_proposal_ms=(time.perf_counter()-t0)*1000)
        proposals=[]
        for rank,(score,q,group) in enumerate(kept,1):
            identity=hashlib.sha1(np.ascontiguousarray(q).view(np.uint8)).hexdigest()[:16]
            proposals.append(dict(rank=rank,candidate_id=identity,rvec=q[:3].tolist(),
                                  tvec=q[3:6].tolist(),axis='z',theta1_deg=float(np.degrees(q[6])),
                                  theta2_deg=float(np.degrees(q[7])),source='C0_pointset_P3P',
                                  source_key=f'C0_group{group}',retrieval_distance=score))
        return proposals
