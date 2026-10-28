"""固定视频色板分类；保留几何过滤与既有位板接口。"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from core.shared import LAYER_FACELETS
from core.pipeline.interfaces import BaseBitboardSynthesizer
from .bitboard_synthesizer import (sample_observation, build_bitboard, ALL_ROTATIONS,
                                  _CENTER_IDX_TO_FACE, LAB_WEIGHTS, FACE_BIAS)


def assign_pooled(samples, model):
    """r90唯一命中锁色，r95门控与显式弃权，容量上限9。"""
    distances=model.distances(samples.lab)
    valid=samples.valid.copy()
    colors=np.full(54,7,int);locked={};overflow=set()
    nearest=distances.argmin(axis=1)
    observed={face:int(nearest[i]) for i,face in _CENTER_IDX_TO_FACE.items()
              if valid[i] and distances[i,nearest[i]]<=model.p95[nearest[i]]}
    anchors={face:observed[face] for i,face in _CENTER_IDX_TO_FACE.items()
             if face in observed and observed[face] not in (4,5)
             and distances[i,observed[face]]<=model.p90[observed[face]]}
    layout=sigma=None
    if len(anchors)>=2:
        matches=[(layout,sigma) for layout,sigma in ALL_ROTATIONS
                 if all(layout[f]==c for f,c in anchors.items())]
        if len(matches)==1:layout,sigma=matches[0]
    if layout is None and len(observed)>=2:
        def score(pair):
            return sum(float(np.sum(((model.centers[c]-model.centers[pair[0][f]])*LAB_WEIGHTS)**2))
                       for f,c in observed.items())
        layout,sigma=min(ALL_ROTATIONS,key=score)
    for i in np.flatnonzero(valid):
        hits=np.flatnonzero(distances[i]<=model.p90)
        if len(hits)==1:locked[int(i)]=int(hits[0])
    if layout is not None:
        for i,face in _CENTER_IDX_TO_FACE.items():
            if valid[i] and distances[i,layout[face]]<=model.p95[layout[face]]:
                locked[i]=layout[face]
    for cid in range(6):
        indices=sorted((i for i,c in locked.items() if c==cid),key=lambda i:distances[i,cid])
        for i in indices[9:]:del locked[i];overflow.add(i)
    for i,c in locked.items():colors[i]=c
    free=[int(i) for i in np.flatnonzero(valid) if i not in locked and i not in overflow]
    slots=[c for c in range(6) for _ in range(9-list(locked.values()).count(c))]
    if free:
        cost=np.full((len(free),len(slots)+len(free)),1e6)
        cost[:,len(slots):]=1.00001
        for row,i in enumerate(free):
            for col,c in enumerate(slots):
                if distances[i,c]>model.p95[c]:continue
                value=(distances[i,c]/model.p95[c])**2/max(float(samples.dominant_fraction[i]),1e-5)
                if layout is not None and layout[i // 9]==c:value*=FACE_BIAS
                cost[row,col]=value
        rows,cols=linear_sum_assignment(cost)
        for row,col in zip(rows,cols):
            if col<len(slots) and cost[row,col]<1.00001:colors[free[row]]=slots[col]
    return colors.tolist(),sigma,locked,distances


class PooledSynthesizer(BaseBitboardSynthesizer):
    def __init__(self,K,model):
        model.validate();self.K=np.asarray(K,float);self.model=model

    def process(self,obs):
        if obs.rvec is None or obs.tvec is None or obs.theta1_deg is None or obs.theta2_deg is None:return
        samples=sample_observation(obs,self.K)
        # 无角点约束的层不参与容量竞争。
        for layer in obs.unreliable_layers or []:
            samples.valid[list(LAYER_FACELETS[layer])]=False
        colors,sigma,locked,distances=assign_pooled(samples,self.model)
        for i,c in enumerate(colors):
            if (c in (4,5) and samples.cosines[i]<.5) or (c==0 and samples.cosines[i]<.3):colors[i]=7
        physical=colors.copy()
        if sigma is not None:
            normals=np.array([[0,0,1],[0,1,0],[1,0,0],[0,0,-1],[0,-1,0],[-1,0,0]])
            physical=[7]*54
            for pf,n in enumerate(normals):
                bf=int(np.argmin(np.linalg.norm(normals-(sigma@n),axis=1)))
                physical[pf*9:pf*9+9]=colors[bf*9:bf*9+9]
        obs.colors_array=colors;obs.sigma=sigma
        obs.cube_state=build_bitboard(physical,obs.theta1_deg,obs.theta2_deg)
        obs.facelet_lab=samples.lab;obs.facelet_sample_pixels=samples.pixels
        obs.facelet_confidences=samples.dominant_fraction
        obs.facelet_vis_mask=samples.valid & (np.asarray(colors)!=7)
        # 视频模型为欧氏距离，不能冒充原马氏距离输出。
        obs.facelet_mahal_dist=None
        obs.facelet_locked=np.array([i in locked and colors[i]!=7 for i in range(54)])
        obs.facelet_r90_mask=None
