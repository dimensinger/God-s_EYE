"""独立人工验证集：准备、盲标注与续标；不载入算法颜色预测。"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from core.pipeline.geometry_cache import GeometryCache, write_json, digest_file
from core.shared.video_reader import VideoReader
from .bitboard_synthesizer import sample_observation
from .video_pool import stratified_sample


def prepare_validation(video,geometry,selection,output,count=20,seed=43):
    output=Path(output)
    if (output/'validation.json').exists():raise FileExistsError('validation already exists; use annotate to resume')
    cache=GeometryCache(geometry,video)
    calibration=json.loads(Path(selection).read_text())
    fingerprint=digest_file(cache.directory/'manifest.json')
    if calibration.get('video_sha256')!=cache.manifest['video_sha256'] or calibration.get('geometry_fingerprint')!=fingerprint:
        raise ValueError('selection belongs to a different geometry cache')
    excluded=set(calibration['selected_frames'])
    ids=[r['observation']['frame_id'] for r in cache.records()
         if r['status']=='passed' and (r['observation']['pose_reliability'] or {}).get('reliable')
         and r['observation']['frame_id'] not in excluded]
    selected=stratified_sample(ids,count,seed)
    output.mkdir(parents=True,exist_ok=True);(output/'frames').mkdir(exist_ok=True)
    entries=[]
    for obs,record in cache.decode(video,VideoReader,set(selected)):
        samples=sample_observation(obs,np.asarray(cache.manifest['K']))
        image=f'frames/f{obs.frame_id}.png'
        if not cv2.imwrite(str(output/image),obs.image_bgr):raise OSError('validation frame write failed')
        # 不按颜色采样是否成功挑选贴纸，以便人工记录遮挡与投影错误。
        for i,poly in enumerate(samples.polygons):
            if poly is None or not np.isfinite(poly).all():continue
            x,y,w,h=cv2.boundingRect(np.int32(poly))
            if x+w<=0 or y+h<=0 or x>=obs.image_bgr.shape[1] or y>=obs.image_bgr.shape[0]:continue
            entries.append(dict(key=f'{obs.frame_id}:{i}',frame_id=obs.frame_id,facelet=i,
                                image=image,polygon=poly.tolist()))
    manifest=dict(version=1,geometry_fingerprint=fingerprint,video_sha256=cache.manifest['video_sha256'],geometry_cache=str(cache.directory.resolve()),
                  calibration_frames=sorted(excluded),selected_frames=selected,requested=count,actual=len(selected),
                  seed=seed,entries=entries)
    write_json(output/'validation.json',manifest)
    write_json(output/'labels.json',dict(version=1,labels={}))
    return manifest


class AnnotationStore:
    """人工标签单独存储；每次编辑原子保存，支持撤销与续标。"""
    def __init__(self,directory):
        self.directory=Path(directory)
        self.manifest=json.loads((self.directory/'validation.json').read_text())
        if self.manifest['version']!=1:raise ValueError('unsupported validation version')
        self.entries=self.manifest['entries']
        self.path=self.directory/'labels.json'
        self.labels=json.loads(self.path.read_text())['labels'] if self.path.exists() else {}
        self.keys={e['key'] for e in self.entries};self.history=[]
        if not set(self.labels)<=self.keys:raise ValueError('labels do not belong to this validation set')
    def save(self):write_json(self.path,dict(version=1,labels=self.labels))
    def label(self,key,status,color=None):
        if key not in self.keys:raise ValueError('unknown sample')
        if status not in ('color','unclear','projection_error'):raise ValueError('invalid status')
        if status=='color' and color not in range(6):raise ValueError('invalid color')
        self.history.append((key,self.labels.get(key)))
        self.labels[key]=dict(status=status,color=int(color) if status=='color' else None)
        self.save()
    def undo(self):
        if not self.history:return None
        key,previous=self.history.pop()
        if previous is None:self.labels.pop(key,None)
        else:self.labels[key]=previous
        self.save();return key
    def next_unlabelled(self):
        return next((i for i,e in enumerate(self.entries) if e['key'] not in self.labels),0)


def render_annotation(store,index):
    """原图编号+当前贴纸放大；只显示人工标签，不接受预测参数。"""
    entry=store.entries[index];image=cv2.imread(str(store.directory/entry['image']))
    if image is None:raise ValueError('missing validation image')
    h,w=image.shape[:2];scale=min(1000/w,620/h)
    overview=cv2.resize(image,(int(w*scale),int(h*scale)))
    canvas=np.full((800,1400,3),35,np.uint8)
    for e in store.entries:
        if e['frame_id']!=entry['frame_id']:continue
        poly=np.int32(np.asarray(e['polygon'])*scale)
        color=(0,255,255) if e['key']==entry['key'] else (220,220,220)
        cv2.polylines(overview,[poly],True,color,2 if e['key']==entry['key'] else 1)
        center=poly.mean(axis=0).astype(int)
        cv2.putText(overview,str(e['facelet']),tuple(center),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1)
    canvas[60:60+overview.shape[0],:overview.shape[1]]=overview
    poly=np.asarray(entry['polygon']);x,y,bw,bh=cv2.boundingRect(np.int32(poly))
    x0=max(0,x-10);y0=max(0,y-10);x1=min(w,x+bw+10);y1=min(h,y+bh+10)
    crop=image[y0:y1,x0:x1]
    if crop.size:
        factor=min(370/crop.shape[1],370/crop.shape[0])
        crop=cv2.resize(crop,(max(1,int(crop.shape[1]*factor)),max(1,int(crop.shape[0]*factor))))
        # 放大图标明实际待标注四边形，原始像素仍可见。
        cv2.polylines(crop,[np.int32((poly-[x0,y0])*factor)],True,(0,255,255),1)
        canvas[80:80+crop.shape[0],1020:1020+crop.shape[1]]=crop
    text=[f"{index+1}/{len(store.entries)} frame={entry['frame_id']} sticker={entry['facelet']}",
          'w white | y yellow | g green | b blue | r red | o orange',
          'u unclear | e projection error | z undo | n next | p previous | q save/exit',
          f"Human label: {store.labels.get(entry['key'], 'unlabelled')}  Labelled: {len(store.labels)}"]
    for i,line in enumerate(text):cv2.putText(canvas,line,(15,30 if i==0 else 690+i*25),cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),1)
    return canvas


def annotate(directory):
    store=AnnotationStore(directory)
    if not store.entries:raise ValueError('no validation samples')
    index=store.next_unlabelled();keys={ord(k):c for k,c in zip('wygbro',range(6))}
    try:
        while True:
            cv2.imshow('Color validation - human labels only',render_annotation(store,index))
            key=cv2.waitKeyEx(0)
            if key in (ord('q'),27):break
            if key in keys:store.label(store.entries[index]['key'],'color',keys[key]);index=(index+1)%len(store.entries)
            elif key in (ord('u'),ord('e')):
                store.label(store.entries[index]['key'],'unclear' if key==ord('u') else 'projection_error');index=(index+1)%len(store.entries)
            elif key==ord('z'):
                undone=store.undo()
                if undone is not None:index=next(i for i,e in enumerate(store.entries) if e['key']==undone)
            elif key in (ord('n'),32):index=(index+1)%len(store.entries)
            elif key==ord('p'):index=(index-1)%len(store.entries)
    finally:store.save();cv2.destroyAllWindows()


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare');prepare.add_argument('--video',required=True);prepare.add_argument('--geometry',required=True)
    prepare.add_argument('--selection',required=True);prepare.add_argument('--output',required=True)
    prepare.add_argument('--count',type=int,default=20);prepare.add_argument('--seed',type=int,default=43)
    app=sub.add_parser('annotate');app.add_argument('directory')
    args=parser.parse_args()
    if args.command=='prepare':prepare_validation(args.video,args.geometry,args.selection,args.output,args.count,args.seed)
    else:annotate(args.directory)

if __name__=='__main__':main()
