"""审计视觉标签，选取每类500张独立真实裁剪，保存可检查的数据集。"""
import argparse,json,shutil,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core.pipeline.geometry_cache import digest_file,write_json
from review_color_dataset import load,CODES,IDS

def finalize(root,target=500):
    records,labels=load(root);labels={key:row for key,row in labels.items() if row.get('mask_valid_pixels',0)>=25};names=list(CODES.values());counts=Counter(r['label'] for r in labels.values())
    if any(counts[name]<target for name in names):raise ValueError(f'not enough multimodal reviewed labels yet: {counts}')
    selected=[];global_hashes=set();rng=np.random.default_rng(42)
    for name in names:
        rows=[r for r in labels.values() if r['label']==name];by_video=defaultdict(list)
        for r in rows:
            actual=digest_file(root/r['paths']['candidates'])
            if actual!=r['sha256']:raise ValueError('crop fingerprint mismatch')
            if actual in global_hashes:continue
            by_video[r['video']].append(r)
        for video in by_video:
            # 打散来源时间，避免仅用先标的连续片段。
            by_video[video].sort(key=lambda r:(r['timestamp_s'],r['facelet']));rng.shuffle(by_video[video])
        picks=[];picked=Counter()
        while len(picks)<target:
            available=[v for v in by_video if by_video[v]]
            if not available:raise ValueError(f'not enough unique real crops for {name}')
            video=min(available,key=lambda v:picked[v]);r=by_video[video].pop()
            if r['sha256'] in global_hashes:continue
            global_hashes.add(r['sha256']);picked[video]+=1;picks.append(r)
        for r in picks:
            path=f'{name}/{r["id"]}.png';shutil.copy2(root/r['paths']['candidates'],root/path)
            selected.append(dict(id=r['id'],label=name,color_id=IDS[name],video=r['video'],video_sha256=r['video_sha256'],source_frame_id=r['source_frame_id'],timestamp_s=r['timestamp_s'],facelet=r['facelet'],image=path,mask=r['paths']['masks'],raw_crop=r['paths']['raw_crops'],source_context=r['context'],sha256=r['sha256'],annotation_source=r['annotation_source'],review_page=r['review_page'],review_tile=r['review_tile'],mask_overlap=r['mask_overlap'],pose_source=r['pose_source']))
        # 最终七个类别文件夹各恰好500；额外已审图仍留在candidates和视觉标签日志。
        keep={r['id']+'.png' for r in picks}
        for image in (root/name).glob('*.png'):
            if image.name not in keep:image.unlink()
    assert len(selected)==7*target and len({r['sha256'] for r in selected})==7*target
    manifest=dict(version=1,target_per_class=target,classes=names,color_encoding={name:IDS[name] for name in names},samples=selected,annotation='assistant multimodal image review; not predictions',source_files=[str(ROOT/'test_Vedio/IMG_1912.MOV'),str(ROOT/'test_Vedio/finaltest.MOV')],crop='facelet projected bounding rectangle, RGB masked by segmentation; target facelet intersection mask separately saved',deduplication='exact image SHA256',notes=['near-identical adjacent frames remain possible; evaluation must group by video/time','two videos alone do not establish cross-camera or cross-cube generalization'])
    write_json(root/'dataset.json',manifest)
    summary=dict(total=len(selected),classes=dict(Counter(r['label'] for r in selected)),by_video=dict(Counter(r['video'] for r in selected)),by_class_video={name:dict(Counter(r['video'] for r in selected if r['label']==name)) for name in names},unique_image_sha256=len(global_hashes))
    write_json(root/'dataset_audit.json',summary)
    for name in names:
        rows=[r for r in selected if r['label']==name];canvas=np.full((10*110,10*120,3),35,np.uint8)
        for i,r in enumerate(rows[:100]):
            im=cv2.imread(str(root/r['image']));scale=min(112/im.shape[1],83/im.shape[0]);im=cv2.resize(im,(max(1,int(im.shape[1]*scale)),max(1,int(im.shape[0]*scale))));x=(i%10)*120+3;y=(i//10)*110+3;canvas[y:y+im.shape[0],x:x+im.shape[1]]=im;cv2.putText(canvas,r['id'][-13:],(x,y+100),cv2.FONT_HERSHEY_SIMPLEX,.3,(255,255,255),1)
        cv2.imwrite(str(root/'review'/f'final_{name}_100.jpg'),canvas,[cv2.IMWRITE_JPEG_QUALITY,96])
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);args=p.parse_args();print(json.dumps(finalize(args.dataset),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
