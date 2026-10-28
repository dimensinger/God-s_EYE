"""核对主管线诊断与PKL，生成通过/拒绝帧的近景概览。"""
import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def report(directory):
    summary=json.loads((directory/'timing_summary.json').read_text())
    records=[json.loads(p.read_text()) for p in (directory/'diagnostics').glob('*_diag.json')]
    records.sort(key=lambda r:r['frame_id'])
    assert len(records)==summary['processed_frames']
    assert all((directory/'diagnostics'/f"f{r['frame_id']}_diag.jpg").exists() for r in records)
    saved={int(p.name.split('_')[0][1:]) for p in directory.glob('f*_data.pkl')}
    index={int(s) for s in (directory/'frame_index.txt').read_text().split(',') if s}
    assert saved==index=={r['frame_id'] for r in records if r['status']=='passed'}
    for frame in saved:
        with (directory/f'f{frame}_data.pkl').open('rb') as stream:data=pickle.load(stream)
        colors=list(data['colors_array']);assert len(colors)==54 and all(c in [0,1,2,3,4,5,7] for c in colors)
        assert all(colors.count(c)<=9 for c in range(6))
        assert data['frame_id']==frame and data['source_timestamp_s'] is not None
    passed=[r for r in records if r['status']=='passed'];failed=[r for r in records if r['status']!='passed']
    selection=[]
    if passed:selection=[passed[i] for i in np.linspace(0,len(passed)-1,min(6,len(passed)),dtype=int)]
    for reason in Counter(r['reason'] for r in failed):
        group=[r for r in failed if r['reason']==reason];selection.append(group[len(group)//2])
    selection=selection[:12];cols=4;w,h=390,440;canvas=np.full((((len(selection)+cols-1)//cols)*h,cols*w,3),30,np.uint8)
    mapping=[]
    for i,r in enumerate(selection):
        path=directory/'diagnostics'/f"f{r['frame_id']}_diag.jpg";image=cv2.imread(str(path));box=r['observation'].get('cube_bbox')
        if box:
            x,y,bw,bh=map(int,box);left=max(0,x-40);top=max(160,y+160-40);right=min(1080,x+bw+40);bottom=min(image.shape[0],y+bh+160+40);crop=image[top:bottom,left:right]
        else:crop=image[160:,:min(1080,image.shape[1])]
        if not crop.size:crop=image
        scale=min((w-12)/crop.shape[1],370/crop.shape[0]);crop=cv2.resize(crop,(max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))))
        a=i%cols*w+6;b=i//cols*h+6;canvas[b:b+crop.shape[0],a:a+crop.shape[1]]=crop
        color=(100,240,100) if r['status']=='passed' else (100,180,250)
        cv2.putText(canvas,f"f{r['frame_id']} {r['status']}",(a,b+390),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1)
        cv2.putText(canvas,(r['reason'] or 'pose + colors passed')[:48],(a,b+416),cv2.FONT_HERSHEY_SIMPLEX,.38,(230,230,230),1)
        mapping.append(dict(frame_id=r['frame_id'],status=r['status'],reason=r['reason'],diagnostic=str(path.resolve())))
    cv2.imwrite(str(directory/'diagnostic_overview.jpg'),canvas,[cv2.IMWRITE_JPEG_QUALITY,96])
    (directory/'diagnostic_overview.json').write_text(json.dumps(mapping,indent=2))
    errors=sum(bool(r.get('render_errors')) for r in records)
    verification=dict(processed_frames=len(records),pkl_frames=len(saved),diagnostic_images=len(records),indices_match=True,color_encoding_verified=True,render_error_frames=errors)
    (directory/'verification.json').write_text(json.dumps(verification,indent=2))
    text=['# IMG_2215 当前主管线识别','',f"处理{len(records)}帧；姿态通过{summary['pose_reliable_frames']}帧；完整输出通过{len(saved)}帧。",'每个处理帧均保存诊断JPG和JSON，包括被拒绝的帧。','',
          '使用当前Top16姿态解算及默认legacy D。原视频24mm等效焦距，按长边1920px估计fx=fy=1280px，主点(540,960)；这不是实测标定。','', '|拒绝原因|帧数|','|---|---:|']
    for reason,count in summary['failure_counts'].items():text.append(f'|{reason}|{count}|')
    text+=['',f"![通过与拒绝帧近景概览]({(directory/'diagnostic_overview.jpg').resolve()})",'',
           '概览含6个通过帧（按时间分散选取）及各类拒绝原因的代表帧，不代表人工准确率评估。',
           '前期对照：原入口默认14mm近似K的姿态代价中位数0.238；匹配24mm近似K为0.072。采用后者作为本视频配置，未更改默认可靠性阈值。',
           '拒绝图中主要可见手部遮挡、仅一个可靠中心、多个竞争姿态以及快速转动时关键点不足；详情见逐帧JSON。',
           '原始视频保持不变；训练的颜色MLP尚未接入本次主管线。PKL的54贴纸编码及帧索引已核对。']
    (directory/'report.md').write_text('\n'.join(text)+'\n')
    return verification


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args();print(json.dumps(report(args.directory),indent=2))
