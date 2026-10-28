"""视频标定候选与可复现贴纸颜色池；不依赖已有颜色预测。"""
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from core.pipeline.geometry_cache import write_json, digest_file
from core.pipeline.preprocess import corner_rms
from .bitboard_synthesizer import sample_observation


def stratified_sample(ids, count, seed):
    """按排序后的时间序列等分，分段随机无放回抽取。"""
    ids = np.asarray(sorted(set(ids)), dtype=int)
    if count <= 0: raise ValueError('sample count must be positive')
    if len(ids) <= count: return ids.tolist()
    rng = np.random.default_rng(seed)
    return sorted(int(rng.choice(part)) for part in np.array_split(ids, count))


def candidate_reason(record, K, angle_tol=5.):
    d = record['observation']
    if record.get('status') != 'passed' or not (d['pose_reliability'] or {}).get('reliable'):
        return 'unreliable_pose'
    if not record['real_mask']: return 'fallback_mask'
    if len(d['centers_2d'] or []) < 2: return 'insufficient_centers'
    if len(d['corners_2d'] or []) < 4: return 'insufficient_corners'
    theta = [d['theta1_deg'],d['theta2_deg']]
    if any(t is None or not np.isfinite(t) or abs((t+45)%90-45)>angle_tol for t in theta):
        return 'non_cubic'
    obs = SimpleNamespace(**d)
    for name in ('rvec','tvec','corners_2d'): setattr(obs,name,np.asarray(d[name],float))
    rms = corner_rms(obs,K)
    if rms is None or not np.isfinite(rms) or rms >= 25.: return 'corner_rms'
    return ''


def build_pool(cache, video, reader_factory, directory, *, count=40, seed=42, angle_tol=5.):
    """保存选帧依据、主色样本、原始贴纸裁剪，供聚类检查。"""
    if not 0 <= angle_tol < 45: raise ValueError('angle tolerance must be in [0,45)')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    patches=directory/'patches';patches.mkdir(exist_ok=True)
    K=np.asarray(cache.manifest['K'],float)
    reasons={};candidates=[]
    for record in cache.records():
        fid=record['observation']['frame_id'];reason=candidate_reason(record,K,angle_tol)
        reasons[str(fid)]=reason
        if not reason:candidates.append(fid)
    selected=stratified_sample(candidates,count,seed)
    manifest=dict(video_sha256=cache.manifest['video_sha256'],
                  geometry_fingerprint=digest_file(cache.directory/'manifest.json'),requested=count,actual=len(selected),seed=seed,angle_tolerance=angle_tol,
                  selected_frames=selected,candidate_frames=candidates,reasons=reasons)
    write_json(directory/'selection.json',manifest)
    samples=[]
    for obs, record in cache.decode(video,reader_factory,set(selected)):
        result=sample_observation(obs,K)
        for i in np.flatnonzero(result.valid & (result.cosines >= .5)):
            if obs.unreliable_layers:
                from core.shared import LAYER_FACELETS
                if any(i in LAYER_FACELETS[layer] for layer in obs.unreliable_layers):continue
            x,y,w,h=cv2.boundingRect(np.int32(result.polygons[i]))
            crop=obs.image_bgr[max(0,y):max(0,y+h),max(0,x):max(0,x+w)]
            name=f'f{obs.frame_id}_s{i}.png'
            if crop.size and not cv2.imwrite(str(patches/name),crop): raise OSError('patch write failed')
            samples.append(dict(frame_id=obs.frame_id,facelet=int(i),lab=result.lab[i].tolist(),
                                raw_lab=result.raw_lab[i].tolist(),dominant_fraction=float(result.dominant_fraction[i]),
                                cosine=float(result.cosines[i]),patch=f'patches/{name}' if crop.size else None))
    write_json(directory/'samples.json',samples)
    return samples,manifest
