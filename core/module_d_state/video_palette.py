"""固定视频色板：六类稳健聚类、质量门控与可视化。"""
from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from core.pipeline.geometry_cache import write_json
from .bitboard_synthesizer import STD_LAB_PALETTE, LAB_WEIGHTS, COLOR_NAMES


@dataclass
class VideoPalette:
    """数组均按颜色ID排序，半径使用加权Lab欧氏距离。"""
    centers: np.ndarray
    p90: np.ndarray
    p95: np.ndarray
    counts: np.ndarray
    frame_counts: np.ndarray

    def validate(self):
        if np.shape(self.centers)!=(6,3) or not np.isfinite(self.centers).all():
            raise ValueError('invalid palette centers')
        for a in (self.p90,self.p95,self.counts,self.frame_counts):
            if np.shape(a)!=(6,) or not np.isfinite(a).all():raise ValueError('invalid palette statistics')
        if np.any(self.p90<3) or np.any(self.p95<self.p90):raise ValueError('invalid palette radii')
        if np.any(self.counts<10) or np.any(self.frame_counts<3):raise ValueError('insufficient_color_support')
        distances=np.linalg.norm((self.centers[:,None]-self.centers[None,:])*LAB_WEIGHTS,axis=2)
        for i in range(6):
            for j in range(i):
                if distances[i,j] <= self.p90[i]+self.p90[j]:
                    raise ValueError(f'overlapping_colors:{j},{i}')

    def distances(self, lab):
        return np.linalg.norm((np.asarray(lab)[:,None,:]-self.centers[None,:,:])*LAB_WEIGHTS,axis=2)

    def save(self,path):
        self.validate()
        write_json(path,dict(version=1,weights=LAB_WEIGHTS,**self.__dict__))

    @classmethod
    def load(cls,path):
        data=json.loads(Path(path).read_text())
        if data.pop('version')!=1 or data.pop('weights')!=LAB_WEIGHTS.tolist():
            raise ValueError('incompatible palette')
        model=cls(**{k:np.asarray(v) for k,v in data.items()});model.validate();return model


def fit_palette(samples, *, validate=True):
    """参考色仅初始化与命名，不进行参考色回拉。"""
    if not samples:raise ValueError('empty_color_pool')
    data=np.asarray([s['lab'] for s in samples],float)
    if data.shape!=(len(samples),3) or not np.isfinite(data).all():raise ValueError('invalid_samples')
    reference=np.asarray([STD_LAB_PALETTE[i] for i in range(6)],float)
    centers=reference.copy()
    for _ in range(30):
        labels=np.argmin(np.linalg.norm((data[:,None]-centers[None,:])*LAB_WEIGHTS,axis=2),axis=1)
        new=centers.copy()
        for i in range(6):
            if np.any(labels==i):new[i]=np.median(data[labels==i],axis=0)
        delta=np.max(np.abs(new-centers));centers=new
        if delta<.5:break
    cost=np.sum(((centers[:,None]-reference[None,:])*LAB_WEIGHTS)**2,axis=2)
    rows,cols=linear_sum_assignment(cost)
    ordered=np.empty((6,3));ordered[cols]=centers[rows]
    distances=np.linalg.norm((data[:,None]-ordered[None,:])*LAB_WEIGHTS,axis=2)
    labels=distances.argmin(axis=1)
    p90=np.full(6,3.);p95=p90.copy();counts=np.zeros(6,int);frames=counts.copy()
    for i in range(6):
        indices=np.flatnonzero(labels==i);counts[i]=len(indices)
        frames[i]=len({samples[j]['frame_id'] for j in indices})
        if len(indices):
            p90[i]=max(3.,float(np.percentile(distances[indices,i],90)))
            p95[i]=max(3.,float(np.percentile(distances[indices,i],95)))
    model=VideoPalette(ordered,p90,p95,counts,frames)
    if validate:model.validate()
    return model,labels


def inspect_palette(model,samples,labels,directory,seed=42):
    """每色显示色板与最多24个随机原始贴纸截图，标明来源。"""
    directory=Path(directory);rng=np.random.default_rng(seed)
    for cid in range(6):
        indices=np.flatnonzero(labels==cid)
        if len(indices)>24:indices=rng.choice(indices,24,replace=False)
        canvas=np.full((100+4*110,6*150,3),245,np.uint8)
        bgr=cv2.cvtColor(model.centers[cid].astype(np.float32).reshape(1,1,3),cv2.COLOR_Lab2BGR)[0,0]
        canvas[10:70,10:110]=np.clip(bgr*255,0,255).astype(np.uint8)
        title=f'{COLOR_NAMES[cid]} n={model.counts[cid]} frames={model.frame_counts[cid]} P90={model.p90[cid]:.1f} P95={model.p95[cid]:.1f}'
        cv2.putText(canvas,title,(120,40),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
        for pos,index in enumerate(indices):
            sample=samples[index];x=(pos%6)*150;y=100+(pos//6)*110
            path=sample.get('patch');image=cv2.imread(str(directory/path)) if path else None
            if image is not None:canvas[y:y+80,x:x+140]=cv2.resize(image,(140,80))
            cv2.putText(canvas,f"f{sample['frame_id']} s{sample['facelet']}",(x+2,y+98),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
        if not cv2.imwrite(str(directory/f'cluster_{cid}.jpg'),canvas):raise OSError('inspection write failed')
    write_json(directory/'cluster_membership.json',labels)


def calibrate(samples,directory,seed=42):
    """质量失败可回退；文件读写等工程异常不伪装成标定失败。"""
    directory=Path(directory)
    try:model,labels=fit_palette(samples,validate=False)
    except ValueError as error:
        write_json(directory/'calibration.json',dict(valid=False,reason=str(error)))
        return None,str(error)
    inspect_palette(model,samples,labels,directory,seed)
    reason=''
    try:model.validate()
    except ValueError as error:reason=str(error)
    write_json(directory/'calibration.json',dict(valid=not bool(reason),reason=reason,counts=model.counts,
                                                frame_counts=model.frame_counts,p90=model.p90,p95=model.p95,
                                                centers=model.centers))
    if reason:return None,reason
    model.save(directory/'palette.json')
    return model,''
