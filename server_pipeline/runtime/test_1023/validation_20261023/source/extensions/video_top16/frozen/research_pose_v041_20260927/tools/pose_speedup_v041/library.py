"""Compact complete M0 core templates with exact own visibility and resumable blocks."""
import time
from .common import *
from .geometry import *
from .resources import memory,disk_bytes
from tools.pose_speedup_v02 import layer_geometry

def build(name='M0',orientation_count=None,angle_values=None,distance_count=None):
    require_review('P1');cfg=read(CONFIG);out=RUN/'P2'/name;out.mkdir(parents=True,exist_ok=True)
    rv,quat=orientations(orientation_count or cfg['orientations'],cfg['seed'])
    aa=np.radians(angle_values if angle_values is not None else cfg['angles_deg'])
    angles=np.array([(a,b) for a in aa for b in aa]);distance=np.geomspace(*cfg['distance_range'],distance_count or cfg['distance_bins'])
    N=len(rv)*len(angles)*len(distance);meta=dict(name=name,count=N,rotations=len(rv),angles=len(angles),distances=len(distance),
        stored_fields='core float64(Rview rotvec, distance/L, two radian angles), visible normalized xy float64, mask bool; hidden xy=0',
        precision='float64 geometry; no feature precision changes',angle_values_deg=np.degrees(aa).tolist(),distance_values=distance.tolist())
    if (out/'manifest.json').exists():
        old=read(out/'manifest.json');assert all(old[k]==meta[k] for k in meta)
        if old.get('complete'):return out
    write(out/'manifest.json',meta)
    arrays={}
    for key,shape,dtype in [('core',(N,6),np.float64),('xy',(N,14,2),np.float64),('mask',(N,14),np.bool_)]:
        p=out/f'{key}.npy';arrays[key]=np.lib.format.open_memmap(p,mode='r+' if p.exists() else 'w+',dtype=dtype,shape=shape)
    progress=read(out/'progress.json') if (out/'progress.json').exists() else dict(completed=0,elapsed_seconds=0.)
    K=np.array([[1.,0,2048],[0,1,2048],[0,0,1.]])
    begin=progress['completed'];started=time.perf_counter()
    with layer_geometry.enabled():
        for start in range(begin,N,512):
            stop=min(start+512,N)
            for i in range(start,stop):
                di=i%len(distance);ri=(i//len(distance))%len(rv);ai=i//(len(distance)*len(rv))
                core=np.r_[rv[ri],distance[di],angles[ai]];q=np.r_[rv[ri],0.,0.,distance[di]*L_REF,angles[ai]]
                xy,depth=project(q,np.eye(3));assert depth.min()>0
                mask=visible(q,K,(4096,4096))
                arrays['core'][i]=core;arrays['xy'][i]=np.where(mask[:,None],xy,0.);arrays['mask'][i]=mask
            for array in arrays.values():array.flush()
            mem=memory();assert mem['peak_working_set_bytes']<cfg['budgets']['online_peak_gib']*2**30
            write(out/'progress.json',dict(completed=stop,total=N,elapsed_seconds=progress['elapsed_seconds']+time.perf_counter()-started,**mem))
            if stop%8192==0:print('BUILD',name,stop,N,flush=True)
    used=disk_bytes();assert used<cfg['budgets']['new_artifacts_gib']*2**30
    write(out/'manifest.json',dict(meta,complete=True,wall_seconds=read(out/'progress.json')['elapsed_seconds'],disk_project_bytes=used,**memory()))
    if cfg.get('publish_active_library',True):
        write(RUN/'P2/library_manifest.json',dict(active=name,path=str(out),**read(out/'manifest.json')))
    np.savez(out/'grids.npz',rotvec=rv,quaternion=quat,angles=angles,distance=distance)
    print('LIBRARY_COMPLETE',name,N,flush=True);return out

if __name__=='__main__':build()
