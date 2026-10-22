"""从既有运行逐帧导出诊断图；核对BGR哈希，不重跑模型、不推断错误原因。"""
import argparse, hashlib, json, pickle, sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.shared.video_reader import VideoReader
from core.shared.cube_model import (facelet_positions_with_morphology as positions,
    facelet_uv_axes_with_morphology as axes, facelet_outward_normals_with_morphology as normals,
    project_facelet_polygon)
from core.temporal.beam_core.visualizer import draw_unfolded_net, COLOR_BGR, COLOR_NAMES

def label(im,text,xy=(15,28),scale=.6,color=(240,240,240)):
    cv2.putText(im,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(im,text,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)

def panel(im,box,title,size=520):
    x1,y1,x2,y2=box;crop=im[y1:y2,x1:x2];scale=min(size/crop.shape[1],(size-40)/crop.shape[0]);small=cv2.resize(crop,(max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))))
    out=np.full((size,size,3),28,np.uint8);x=(size-small.shape[1])//2;y=40+(size-40-small.shape[0])//2;out[y:y+small.shape[0],x:x+small.shape[1]]=small;label(out,title);return out

def projection(im,pose,colors,K,colored=False, highlights=(), mismatches=()):
    out=im.copy()
    if pose is None:return out
    a=(pose.get('axis','z'),pose['theta1_deg'],pose['theta2_deg']);ps=positions(*a);uv=axes(*a);ns=normals(*a)
    rv=np.asarray(pose['rvec'],float).reshape(3,1);tv=np.asarray(pose['tvec'],float).reshape(3,1);R=cv2.Rodrigues(rv)[0];pc=ps@R.T+tv.reshape(1,3)
    for i in range(54):
        if np.dot(ns[i]@R.T,-pc[i])<=0:continue
        poly=project_facelet_polygon(ps[i],uv[i,0],uv[i,1],rv,tv,K)
        if poly is None or not np.isfinite(poly).all():continue
        poly=np.rint(poly).astype(np.int32)
        cv2.polylines(out,[poly],True,(0,0,255) if i in mismatches else (0,255,255) if i in highlights else (230,230,230),2 if i in highlights or i in mismatches else 1,cv2.LINE_AA)
        if colored and colors is not None:
            xy=tuple(np.rint(poly.mean(axis=0)).astype(int));c=int(colors[i]);cv2.circle(out,xy,4,COLOR_BGR[c],-1);label(out,f'{i}:{COLOR_NAMES[c]}',(xy[0]+3,xy[1]),.25)
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--video',required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--experiment',type=Path);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'frames').mkdir();(a.output/'records').mkdir()
    timings=[json.loads(x) for x in (a.run/'frame_timings.jsonl').read_text().splitlines()];posefile=(a.run/'pose_results.jsonl').open();search={r['frame']:r for r in map(json.loads,(a.run/'search_frames.jsonl').read_text().splitlines())};K=np.asarray(json.loads((a.run/'camera.json').read_text())['K']);reader=VideoReader(a.video,color_conversion='lut');index=[]
    experiment=json.loads((a.experiment/'diagnostic_trace.json').read_text()) if a.experiment else {}
    for t in timings:
        fid=t['frame_id'];pr=json.loads(next(posefile));assert pr['frame_id']==fid
        ok,im=reader.read();assert ok and reader.last_pts==t['pts'];assert hashlib.sha256(im.tobytes()).hexdigest()==t['bgr_sha256']
        record=pr.get('effective_record') or {};raw=pr.get('raw_record') or {};box=record.get('roi_xyxy') or record.get('locator_box_xyxy')
        if not box:box=[0,0,im.shape[1],im.shape[0]]
        x1,y1,x2,y2=map(int,box);pad=30;box=[max(0,x1-pad),max(0,y1-pad),min(im.shape[1],x2+pad),min(im.shape[0],y2+pad)]
        kp=im.copy()
        effective={tuple(q['xy_full']) for q in record.get('points',[])}
        for q in raw.get('points',[]):
            xy=tuple(np.rint(q['xy_full']).astype(int));active=tuple(q['xy_full']) in effective;c=((50,255,50) if q['kind']=='center' else (0,230,255)) if active else (140,140,140)
            cv2.circle(kp,xy,4,c,1);label(kp,f"{q['kind'][0]} {q['confidence']:.2f}",(xy[0]+5,xy[1]-5),.3,c)
        candidates=((pr.get('prediction') or {}).get('prediction') or {}).get('candidates',[])
        pose=dict(candidates[0]) if candidates else None;contract=pr.get('angle_grid_contract');rawcolors=contract.get('raw_colors_array') if contract else None
        saved=None;pkl=a.run/f'f{fid}_data.pkl'
        if pkl.exists():
            with pkl.open('rb') as f:saved=pickle.load(f)
            # 最终已用姿态取自PKL；原始角度取同帧采样合同，不能混用规范化颜色。
            pose={k:saved[k] for k in ['rvec','tvec','axis','theta1_deg','theta2_deg']}
        if pose and contract:pose['theta1_deg'],pose['theta2_deg']=contract['raw_theta_deg']
        ex=experiment.get(str(fid));added=[];bad=[]
        if ex:
            assert saved is not None and contract is not None
            mapping=contract['source_index_for_normalized_grid'];rawcolors=[7]*54
            for j,i in enumerate(mapping):rawcolors[i]=ex['body_colors'][j]
            added=[mapping[j] for j in ex['added_indices']];bad=[mapping[j] for j in ex['body_mismatch_indices']]
        poseim=projection(im,pose,None,K);colorim=projection(im,pose,rawcolors,K,True,added,bad)
        canvas=np.full((1250,1560,3),22,np.uint8)
        canvas[160:680,0:520]=panel(im,box,'Original crop')
        canvas[160:680,520:1040]=panel(kp,box,'Keypoints: center green / vertex yellow')
        canvas[160:680,1040:1560]=panel(poseim,box,'Recorded pose / RAW layer angles')
        canvas[680:1200,0:520]=panel(colorim,box,'RAW sample index : CNN color')
        cols=ex['body_colors'] if ex else t.get('color_array_snapshot');net=draw_unfolded_net(cols if cols is not None else [7]*54,title='Stored body-frame colors (not WCA aligned)')
        canvas[680:1200,520:1040]=cv2.resize(net,(520,520))
        if ex:
            net_state=draw_unfolded_net(ex['engine_state'],title='Final rank0 state (hypothesis, NOT truth)')
            canvas[680:1200,1040:1560]=cv2.resize(net_state,(520,520))
        else:canvas[680:1200,1040:1560]=panel(im,[0,0,im.shape[1],im.shape[0]],'Full frame context')
        label(canvas,f"Frame {fid:06d}   PTS {t['pts']}   {t['timestamp_s']:.6f}s   {t['status'].upper()}",(18,28),.75)
        label(canvas,f"Stage {t.get('stop_stage','')}  Reason: {t.get('failure_reason') or 'accepted'}",(18,57))
        angles='N/A' if pose is None else f"{pose['theta1_deg']:.3f}, {pose['theta2_deg']:.3f}"
        label(canvas,f"Raw theta: {angles}; gray keypoints = excluded. '?' = UNKNOWN; no saved mask pixels.",(18,85),.55)
        sr=search.get(fid);line='Search: not consumed (rejected frame)' if sr is None else f"Search: {sr['tracking_status']} | gap {sr['gap']} | depth {sr['depth_limit']} | best mismatches {sr['best_mismatches']}"
        if ex:
            tr=ex['trace'];line=f"FINAL rank0: residual {tr['mismatches']} | gap {tr['gap']} | depth {tr['depth_limit']} | moves {' '.join(tr['moves']) or '-'} | added {len(added)} | fallback {ex['conflict_fallback']}"
        label(canvas,line,(18,113),.55);label(canvas,'AREA 0.75% non-RO | yellow=new sample; red=rank0 disagreement (NOT confirmed error)' if a.experiment else 'Cached outputs only. Gate pass/fail is not a manual correctness label.',(18,143),.55)
        label(canvas,'No pose/colors recorded = blank overlay / gray net. Image SHA256 checked against original run.',(18,1230),.6)
        filename=f'frames/f{fid:06d}.jpg';assert cv2.imwrite(str(a.output/filename),canvas,[cv2.IMWRITE_JPEG_QUALITY,94])
        item=dict(frame_id=fid,pts=t['pts'],timestamp_s=t['timestamp_s'],accepted=t['accepted'],reason=t.get('failure_reason'),image=filename,record=f'records/f{fid:06d}.json')
        detail=dict(timing=t,pose=pr,search=sr,experiment=ex,visualization=dict(pose_source='saved PKL + raw angle contract' if saved is not None else 'recorded candidate 0; not necessarily accepted',color_source='angle_grid_contract.raw_colors_array',net_source='frame_timings.color_array_snapshot',bgr_hash_verified=True,crop=box))
        (a.output/item['record']).write_text(json.dumps(detail,ensure_ascii=False));item.update(added=len(added),residual=None if ex is None else ex['trace']['mismatches'],fallback=bool(ex and ex['conflict_fallback']));index.append(item)
        if (fid+1)%50==0:print(f'{fid+1}/{len(timings)}',flush=True)
    assert not reader.read()[0];reader.release();assert not posefile.readline()
    (a.output/'index.json').write_text(json.dumps(index,ensure_ascii=False));(a.output/'verification.json').write_text(json.dumps(dict(frames=len(index),accepted=sum(x['accepted'] for x in index),all_pts_and_bgr_hashes_match=True,images=len(list((a.output/'frames').glob('*.jpg'))),model_inference_rerun=False,experiment=None if a.experiment is None else str(a.experiment)),indent=2))
    html='''<!doctype html><meta charset="utf-8"><title>IMG_2251 逐帧诊断</title><style>body{background:#17191d;color:#eee;font:16px system-ui;margin:20px}header{position:sticky;top:0;background:#17191d;padding:12px}button,input,select{font:inherit;padding:6px}img{width:100%;max-width:1560px}a{color:#8dcaff}</style><header><b>IMG_2251：918帧诊断</b> <button onclick="step(-1)">上一帧</button> <button onclick="step(1)">下一帧</button> <input id="num" type="number" value="0" min="0" max="917" onchange="show(+this.value)" style="width:90px"> <select id="filter" onchange="show(0)"><option value="all">全部帧</option><option value="yes">接纳帧</option><option value="no">拒绝帧</option></select> <a id="record">该帧JSON</a><div id="info"></div><small>方向键翻页。接纳/拒绝是程序门控状态，不代表人工判定正确/错误。灰色关键点为剔除点；灰色贴片为UNKNOWN。缓存未保存掩膜像素，未伪造掩膜。</small></header><img id="img"><script>const rows=DATA;let current=0;function eligible(r){return filter.value==='all'||r.accepted===(filter.value==='yes')}function show(n){let r=rows.find(r=>r.frame_id>=n&&eligible(r));if(!r)return;current=r.frame_id;num.value=current;img.src=r.image;record.href=r.record;info.textContent=`帧 ${current} / 917 · ${r.timestamp_s.toFixed(3)} 秒 · ${r.accepted?'接纳':'拒绝'} · ${r.reason||''}`;}function step(d){let n=current+d;while(n>=0&&n<rows.length){if(eligible(rows[n])){show(n);return;}n+=d;}}document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;if(e.key==='ArrowRight')step(1);if(e.key==='ArrowLeft')step(-1);});show(0);</script>'''.replace('DATA',json.dumps(index,ensure_ascii=False))
    if a.experiment:
        html=html.replace('IMG_2251：918帧诊断','IMG_2251：面积放宽版 · 918帧').replace('<option value="yes">','<option value="added">新增色块帧</option><option value="residual">轨迹残差>2</option><option value="yes">')
        html=html.replace("return filter.value==='all'||r.accepted===(filter.value==='yes')", "return filter.value==='all'||(filter.value==='added'?r.added>0:filter.value==='residual'?r.residual>2:filter.value==='yes'?r.accepted:!r.accepted)")
        html=html.replace('缓存未保存掩膜像素，未伪造掩膜。','黄框=新增色块，红框=与最终rank0轨迹不一致（不代表该色块一定识别错误）。右下为搜索假设状态。375、743帧回退原观测。')
        html=html.replace('show(0);</script>', 'show(Number(location.hash.slice(1))||0);</script>').replace('num.value=current;','num.value=current;history.replaceState(null,"","#"+current);')
    (a.output/'index.html').write_text(html);print('DONE',len(index),flush=True)
if __name__=='__main__':main()
