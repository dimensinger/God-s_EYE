"""顺序精确解码抽帧，运行现有A/B/C和新CNN D，保留可审计伪标签。"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import time
import cv2
import numpy as np
from core.pipeline.observation import FrameObservation
from core.pipeline.geometry_cache import digest_file, write_json
from core.pipeline.preprocess import corner_rms
from core.shared.video_reader import VideoReader
from core.shared.inference_backend import InferenceBackend
from core.module_a_detection import KeypointDetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.top16_solver import Top16GeometrySolver
from core.module_d_state.cnn_synthesizer import CNNSynthesizer
from .data import canonicalize, letterbox, draw_net
from .teacher_backend import NearTeacherBackend

ROOT = Path(__file__).resolve().parents[1]

def build(a):
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output/'images').mkdir()
    seg = ROOT/'models/segmentation/seg_best_edition3.pt'
    segmenter = YOLOCubeSegmenter(str(seg), conf_threshold=.1, device='cpu')
    sources = []
    rows, audit = [], []
    manifest = dict(version=1, label_type='pipeline_pseudo_labels', face_order='URFDLB',
                    unknown=7, input='full RGB letterbox; no detector/pose/mask at student inference',
                    size=a.size, sample_hz=a.hz, min_confidence=a.confidence,
                    segmentation=dict(path=str(seg), sha256=digest_file(seg)),
                    color=dict(path=str(a.color_model.resolve()), sha256=digest_file(a.color_model)),
                    code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    teacher_near_domain=a.near_domain, sources=sources, samples=rows, complete=False)
    resources = list((ROOT/'models/video_top16').rglob('*'))
    if a.near_domain:
        near=Path(os.environ.get('PHASE2_NEAR_ASSETS',ROOT/'output/finaltest_settings_investigation'))
        resources += [near/'near_library'/name for name in ['core.npy','xy.npy','mask.npy']]
        resources += [near/'near_config.json']
    manifest['teacher_resources']={str(p.resolve()):digest_file(p) for p in resources if not p.is_dir()}
    write_json(a.output/'dataset.json',manifest)
    for video in a.videos:
        reader = VideoReader(str(video))
        fps = reader.get(5)
        stride = max(1, round(fps/a.hz))
        width,height = int(reader.get(3)), int(reader.get(4))
        scale=min(1.,1920/max(width,height))
        width,height=round(width*scale),round(height*scale)
        # 依据已有IMG标定估算与finaltest元数据，保留未实测标定属性。
        focal = max(width,height)*(24 if video.stem=='IMG_1912' else 14)/36
        K = np.array([[focal,0,width/2],[0,focal,height/2],[0,0,1.]])
        sources.append(dict(video=str(video.resolve()),sha256=digest_file(video),fps=fps,
                            K=K.tolist(),camera_status='estimated_not_calibrated',stride=stride))
        synthesizer = CNNSynthesizer(K, a.color_model)
        started = time.perf_counter()
        with (NearTeacherBackend() if a.near_domain else InferenceBackend()) as backend:
            detector,solver = KeypointDetector(backend=backend),Top16GeometrySolver(K,backend=backend)
            try:
                # 只对选中帧做昂贵的HLG转换；所有压缩帧仍顺序解码，不用PTS近似seek。
                for fid, frame in enumerate(reader._decoder):
                    if fid%stride: continue
                    if a.limit and fid//stride >= a.limit: break
                    image=reader._display_frame(frame)
                    if image.shape[:2] != (height,width):
                        image=cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
                    obs=FrameObservation(fid,image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),source_frame_id=fid,source_timestamp_s=reader.last_timestamp_s)
                    entry=dict(video=video.stem,frame_id=fid,timestamp_s=reader.last_timestamp_s)
                    reason='accepted'
                    try:
                        detector.process(obs)
                        if obs.cube_bbox is None: reason='no_cube'
                        else:
                            segmenter.process(obs)
                            if obs.cube_mask is None: reason='no_segmentation'
                            else:
                                solver.process(obs)
                                entry['pose_reliability']=obs.pose_reliability
                                if obs.rvec is None or not (obs.pose_reliability or {}).get('reliable'): reason='pose_rejected'
                                else:
                                    rms=corner_rms(obs,K);entry['corner_rms']=rms
                                    if rms is not None and rms>=25: reason='corner_rms'
                                    else:
                                        synthesizer.process(obs)
                                        if obs.sigma is None: reason='ambiguous_centers'
                                        else:
                                            labels=np.asarray(obs.colors_array)
                                            conf=np.asarray(obs.facelet_confidences)
                                            labels[conf<a.confidence]=7
                                            # 规范方向依赖两个高置信中心，不补填不可见中心。
                                            if sum(labels[i]!=7 for i in [4,13,22,31,40,49])<2: reason='low_confidence_centers'
                                            elif (labels!=7).sum()<8: reason='few_labels'
                                            else:
                                                labels=canonicalize(labels,obs.sigma)
                                                conf=canonicalize(conf,obs.sigma)
                                                name=f'{video.stem}_{fid:06d}'
                                                path=a.output/'images'/f'{name}.png'
                                                small=letterbox(image,a.size)
                                                if not cv2.imwrite(str(path),small): raise IOError(path)
                                                rows.append(dict(id=name,video=video.stem,frame_id=fid,timestamp_s=reader.last_timestamp_s,
                                                    image=str(path.relative_to(a.output)),image_sha256=digest_file(path),labels=labels.tolist(),
                                                    confidence=conf.tolist(),sigma=np.asarray(obs.sigma).tolist(),
                                                    axis=obs.axis,theta=[obs.theta1_deg,obs.theta2_deg],known=int((labels!=7).sum())))
                                                if len(rows)<=12:
                                                    preview=np.hstack([cv2.resize(small,(216,216)),draw_net(labels)])
                                                    cv2.imwrite(str(a.output/f'preview_{len(rows):02}.jpg'),preview)
                    except Exception as error:
                        entry['error']=repr(error); reason='error'
                        # 环境/模型错误不能变成几千条静默失败。
                        if len(audit)<3: raise
                    entry['reason']=reason;audit.append(entry)
                    with (a.output/'audit.jsonl').open('a') as stream: stream.write(json.dumps(entry,ensure_ascii=False)+'\n')
                    if fid//stride%10==0:
                        print(video.stem,fid,'accepted',sum(r['video']==video.stem for r in rows),'reason',reason,'seconds',round(time.perf_counter()-started),flush=True)
                    write_json(a.output/'dataset.json',manifest)
            finally: reader.release()
    manifest['complete']=True
    manifest['counts']={v.stem:dict(Counter(e['reason'] for e in audit if e['video']==v.stem)) for v in a.videos}
    write_json(a.output/'dataset.json',manifest)
    print(manifest['counts'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--videos',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--color-model',type=Path,default=ROOT/'output/wechat_color_model_20261017/small_color_cnn.onnx')
    p.add_argument('--hz',type=float,default=4)
    p.add_argument('--size',type=int,default=192)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--confidence',type=float,default=.90)
    p.add_argument('--near-domain',action='store_true',help='显式使用已有2–20近距实验模板，仅影响教师')
    build(p.parse_args())
