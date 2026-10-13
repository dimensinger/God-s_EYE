"""跨视频颜色训练候选：真实帧、facelet外接矩形与分割mask，支持恢复。"""
import argparse,json,sys,hashlib,subprocess,tempfile,threading,os
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core.shared.video_reader import VideoReader
from core.pipeline.geometry_cache import GeometryCache,ARRAYS,image_digest,write_json,digest_file
from core.pipeline.observation import FrameObservation
from core.module_d_state.bitboard_synthesizer import (facelet_positions_with_morphology,facelet_uv_axes_with_morphology,facelet_outward_normals_with_morphology,project_facelet_polygon,get_lab_image,_kmeans2)
from core.module_a_detection.detector import KeypointDetector
from core.module_b_segmentation.segmenter_hand import YOLOCubeSegmenter
from core.module_c_pose.top16_solver import Top16GeometrySolver
from core.shared.inference_backend import InferenceBackend
from core.shared.model_resources import worker_environment,pose_python

class NearBackend(InferenceBackend):
    def __init__(self):
        self.minimum_distance=2.;self._temp=tempfile.TemporaryDirectory(prefix='color_dataset_')
        self._stderr=open(Path(self._temp.name)/'worker.log','w+',encoding='utf8');self._lock=threading.Lock()
        env=worker_environment();env['COLOR_DATASET_NEAR_LIBRARY']=str(ROOT/'output/finaltest_settings_investigation/near_library');env['COLOR_DATASET_NEAR_CONFIG']=str(ROOT/'output/finaltest_settings_investigation/near_config.json')
        self._process=subprocess.Popen([pose_python(),'-u',str(ROOT/'scripts/color_dataset_worker.py')],cwd=ROOT/'extensions/video_top16',env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self._stderr,text=True,encoding='utf8',bufsize=1)
        self.last_record=None;self.last_frame_id=None;self.last_result=None

class CandidateWriter:
    def __init__(self,out):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        for name in ['candidates','raw_crops','masks','frames','review']: (self.out/name).mkdir(exist_ok=True)
        self.path=self.out/'candidates.jsonl';self.seen=set()
        if self.path.exists():
            for row in map(json.loads,self.path.read_text().splitlines()):self.seen.add(row['id'])
        self.stream=self.path.open('a')
    def crop(self,obs,K,video,video_sha,source,timestamp,pose_source):
        image=obs.image_bgr;h,w=image.shape[:2]
        axis=obs.axis or 'z';pos=facelet_positions_with_morphology(axis,obs.theta1_deg,obs.theta2_deg);uv=facelet_uv_axes_with_morphology(axis,obs.theta1_deg,obs.theta2_deg);normal=facelet_outward_normals_with_morphology(axis,obs.theta1_deg,obs.theta2_deg)
        R,_=cv2.Rodrigues(obs.rvec);pc=(R@pos.T).T+obs.tvec.reshape(1,3);cos=np.sum((R@normal.T).T*(-pc/np.linalg.norm(pc,axis=1,keepdims=True)),axis=1)
        frame_name=f'{video}_f{source:06d}.jpg';frame_path=self.out/'frames'/frame_name
        if not frame_path.exists():cv2.imwrite(str(frame_path),image,[cv2.IMWRITE_JPEG_QUALITY,90])
        for i in np.flatnonzero(cos>.05):
            key=f'{video}_f{source:06d}_s{i:02d}'
            if key in self.seen:continue
            poly=np.int32(project_facelet_polygon(pos[i],uv[i,0],uv[i,1],obs.rvec,obs.tvec,K));x,y,bw,bh=cv2.boundingRect(poly);x0=max(0,x);y0=max(0,y);x1=min(w,x+bw);y1=min(h,y+bh)
            if x1-x0<8 or y1-y0<8:continue
            raw=image[y0:y1,x0:x1];seg=obs.cube_mask[y0:y1,x0:x1]
            pm=np.zeros(seg.shape,np.uint8);cv2.fillPoly(pm,[poly-[x0,y0]],255);valid=cv2.bitwise_and(pm,seg);ratio=cv2.countNonZero(valid)/max(1,cv2.countNonZero(pm))
            # 展示/训练保存外接矩形，不透视拉正；仅用seg去掉手和背景。
            masked=cv2.bitwise_and(raw,raw,mask=seg)
            scale=min(1.,128/max(raw.shape[:2]));size=(max(1,round(raw.shape[1]*scale)),max(1,round(raw.shape[0]*scale)))
            raw_small=cv2.resize(raw,size,interpolation=cv2.INTER_AREA);masked_small=cv2.resize(masked,size,interpolation=cv2.INTER_AREA);mask_small=cv2.resize(valid,size,interpolation=cv2.INTER_NEAREST)
            paths={name:f'{name}/{key}.png' for name in ['candidates','raw_crops','masks']}
            for name,array in [('candidates',masked_small),('raw_crops',raw_small),('masks',mask_small)]:assert cv2.imwrite(str(self.out/paths[name]),array)
            pixels=raw[cv2.erode(valid,np.ones((3,3),np.uint8))>0];feature={}
            if len(pixels)>=5:
                labs=get_lab_image(pixels.reshape(-1,1,3)).reshape(-1,3);assignment=_kmeans2(labs);counts=np.bincount(assignment,minlength=2);dom=assignment==np.argmax(counts);rgb=pixels[dom][:,::-1].astype(float)
                feature=dict(lab=np.median(labs[dom],axis=0).tolist(),rgb=rgb.mean(axis=0).tolist(),dominant_fraction=float(dom.mean()))
            row=dict(id=key,video=video,video_sha256=video_sha,source_frame_id=source,timestamp_s=timestamp,facelet=int(i),bbox=[x0,y0,x1-x0,y1-y0],polygon=poly.tolist(),paths=paths,context=f'frames/{frame_name}',view_cosine=float(cos[i]),mask_overlap=ratio,mask_valid_pixels=cv2.countNonZero(valid),sha256=digest_file(self.out/paths['candidates']),pose_source=pose_source,features=feature)
            self.stream.write(json.dumps(row)+'\n');self.stream.flush();self.seen.add(key)
    def close(self):self.stream.close()

def cached_img(writer,stride):
    video=ROOT/'test_Vedio/IMG_1912.MOV';cache=GeometryCache(ROOT/'output/img1912_color_pool_20261012/geometry_stage/geometry',video);K=np.array(cache.manifest['K']);reader=VideoReader(str(video))
    rows=[r for r in cache.records() if r['status']=='passed' and r['observation']['frame_id']%stride==0]
    try:
        for count,record in enumerate(rows):
            d=record['observation'];fid=d['source_frame_id'];prefix=f'IMG_1912_f{fid:06d}_'
            if any(key.startswith(prefix) for key in writer.seen):continue
            ok,image=reader.read(fid);assert ok and image_digest(image)==record['image_sha256'] and abs(reader.last_timestamp_s-d['source_timestamp_s'])<1e-6
            vals=d.copy()
            for key in ARRAYS:
                if vals[key] is not None:vals[key]=np.array(vals[key])
            if vals['unreliable_layers'] is not None:vals['unreliable_layers']=set(vals['unreliable_layers'])
            obs=FrameObservation(image_bgr=image,image_gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),**vals)
            with np.load(cache.directory/f"{record['name']}.npz") as z:obs.cube_mask=z['mask']
            writer.crop(obs,K,'IMG_1912',cache.manifest['video_sha256'],fid,reader.last_timestamp_s,'mainline_cached_5_20')
            if count%20==0:print('IMG_1912',count+1,'/',len(rows),'candidates',len(writer.seen),flush=True)
    finally:reader.release()

def fresh_video(writer,name,stride,limit):
    video=ROOT/'test_Vedio'/f'{name}.MOV';sha=digest_file(video);reader=VideoReader(str(video));w,h=int(reader.get(3)),int(reader.get(4));f=max(w,h)*(14./36 if name=='finaltest' else 24./36);K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1]])
    # finaltest缺近距种子，数据集进程使用已验证隔离扩展，不改变生产。
    backend=NearBackend() if name=='finaltest' else InferenceBackend();detector=KeypointDetector(backend=backend);solver=Top16GeometrySolver(K,backend=backend);seg=YOLOCubeSegmenter(str(ROOT/'models/segmentation/seg_best.pt'))
    plan=range(0,int(reader.get(7)),stride);events=writer.out/f'{name}_extraction.jsonl';done=set()
    if events.exists():done={json.loads(line)['source_frame_id'] for line in events.read_text().splitlines()}
    stream=events.open('a');processed=0
    existing_frames={key.rsplit('_s',1)[0] for key in writer.seen}
    try:
        for fid in plan:
            if fid in done or f'{name}_f{fid:06d}' in existing_frames:continue
            if limit and processed>=limit:break
            processed+=1;ok,image=reader.read(fid)
            if not ok:break
            obs=FrameObservation(fid,image,cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),source_frame_id=fid,source_timestamp_s=reader.last_timestamp_s)
            detector.process(obs)
            if obs.cube_bbox is not None:
                seg.process(obs);solver.process(obs)
            reliability=obs.pose_reliability or {};status='rejected'
            if reliability.get('reliable') and obs.cube_mask is not None:
                writer.crop(obs,K,name,sha,fid,reader.last_timestamp_s,'isolated_near_2_20' if name=='finaltest' else 'mainline_5_20');status='extracted'
            stream.write(json.dumps(dict(source_frame_id=fid,timestamp_s=reader.last_timestamp_s,status=status,reliability=reliability,K=K.tolist()))+'\n');stream.flush()
            if processed%10==0:print(name,'processed',processed,'last_frame',fid,'status',status,'candidates',len(writer.seen),flush=True)
    finally:stream.close();backend.close();reader.release()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default=str(ROOT/'output/cross_video_color_dataset_20261012'));p.add_argument('--source',choices=['cached-img','IMG_1912','finaltest'],required=True);p.add_argument('--stride',type=int,default=3);p.add_argument('--limit',type=int,default=0);args=p.parse_args();w=CandidateWriter(args.output)
    try:
        if args.source=='cached-img':cached_img(w,args.stride)
        else:fresh_video(w,args.source,args.stride,args.limit)
    finally:w.close()
if __name__=='__main__':main()
