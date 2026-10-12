"""同几何缓存、同人工验证集的新旧D对照；拒绝或缺失输出不删除样本。"""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from core.pipeline.geometry_cache import GeometryCache, write_json, digest_file
from core.pipeline.pooled_preprocess import replay_colors
from core.shared.video_reader import VideoReader
from .bitboard_synthesizer import BitboardSynthesizer
from .pooled_synthesizer import PooledSynthesizer
from .video_palette import VideoPalette
from .color_validation import AnnotationStore

NAMES=['W','Y','G','B','R','O','UNKNOWN']


def predicted_color(record,facelet,delivered=False):
    if record is None or (delivered and record.get('status')!='passed'):return 7
    colors=record.get('colors')
    if colors is None or len(colors)!=54:return 7
    value=colors[facelet]
    return int(value) if value in range(6) else 7


def metrics(entries,labels,predictions,frames,delivered=False):
    """以人工可判断的全部贴纸为分母；不存在预测视为UNKNOWN。"""
    matrix=np.zeros((6,7),int);projection=unclear=unlabelled=0
    for entry in entries:
        label=labels.get(entry['key'])
        if label is None:unlabelled+=1;continue
        if label['status']=='projection_error':projection+=1;continue
        if label['status']=='unclear':unclear+=1;continue
        truth=label.get('color')
        if label['status']!='color' or truth not in range(6):raise ValueError('invalid human label')
        pred=predicted_color(predictions.get(entry['frame_id']),entry['facelet'],delivered)
        matrix[truth,6 if pred==7 else pred]+=1
    total=int(matrix.sum());known=int(matrix[:,:6].sum());correct=int(np.trace(matrix[:,:6]))
    failed=sum(predictions.get(fid,{}).get('status')!='passed' for fid in frames)
    return dict(judgable=total,known=known,correct=correct,unknown=total-known,
                known_accuracy=correct/known if known else None,coverage=known/total if total else None,
                correct_fraction=correct/total if total else None,
                red_as_orange=int(matrix[4,5]),orange_as_red=int(matrix[5,4]),
                projection_errors=projection,unclear=unclear,unlabelled=unlabelled,
                rejected_frames=failed,total_frames=len(frames),frame_rejection_rate=failed/len(frames) if frames else None,
                seconds=sum(p.get('seconds',0.) for p in predictions.values()),confusion=matrix.tolist())


def confusion_image(matrix,path):
    canvas=np.full((460,760,3),245,np.uint8)
    cv2.putText(canvas,'Rows: human truth; columns: prediction',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
    for c,name in enumerate(NAMES):cv2.putText(canvas,name,(95+c*92,65),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
    for r,name in enumerate(NAMES[:6]):
        cv2.putText(canvas,name,(20,115+r*55),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
        for c in range(7):
            color=(200,240,200) if r==c else (230,230,230)
            cv2.rectangle(canvas,(85+c*92,80+r*55),(175+c*92,133+r*55),color,-1)
            cv2.putText(canvas,str(matrix[r][c]),(100+c*92,115+r*55),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),1)
    if not cv2.imwrite(str(path),canvas):raise OSError('confusion image write failed')


def evaluate(video,geometry,pool_directory,validation,output,legacy_stats=None):
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError('use a fresh evaluation output directory')
    cache=GeometryCache(geometry,video);store=AnnotationStore(validation)
    pool_directory=Path(pool_directory);selection=json.loads((pool_directory/'selection.json').read_text())
    fingerprint=digest_file(cache.directory/'manifest.json')
    for source in (store.manifest,selection):
        if source.get('video_sha256')!=cache.manifest['video_sha256'] or source.get('geometry_fingerprint')!=fingerprint:
            raise ValueError('validation/palette belongs to another geometry cache')
    frames=store.manifest['selected_frames']
    if set(frames)&set(selection['selected_frames']):raise ValueError('calibration/validation frame overlap')
    if not any(label.get('status')=='color' for label in store.labels.values()):
        raise ValueError('human color labels required before accuracy evaluation')
    model=VideoPalette.load(pool_directory/'palette.json');K=np.asarray(cache.manifest['K'])
    output.mkdir(parents=True,exist_ok=True)
    all_predictions={};results={}
    for name,synth in [('legacy',BitboardSynthesizer(K,color_stats_path=legacy_stats)),('video-pool',PooledSynthesizer(K,model))]:
        folder=output/name
        replay_colors(cache,video,VideoReader,synth,K,folder,selected=set(frames))
        predictions={p['frame_id']:p for p in map(json.loads,(folder/'color_predictions.jsonl').read_text().splitlines())}
        all_predictions[name]=predictions
        results[name]=metrics(store.entries,store.labels,predictions,frames)
        results[name]['delivered']=metrics(store.entries,store.labels,predictions,frames,delivered=True)
        confusion_image(results[name]['confusion'],output/f'{name}_confusion.png')
        with (output/f'{name}_confusion.csv').open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(['truth/prediction']+NAMES)
            for label,row in zip(NAMES,results[name]['confusion']):writer.writerow([label]+row)
    differences=[]
    with (output/'samples.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['frame','facelet','human_status','truth','legacy','video_pool','legacy_frame_status','video_pool_frame_status'])
        for entry in store.entries:
            label=store.labels.get(entry['key'],{})
            records=[all_predictions[name].get(entry['frame_id']) for name in ('legacy','video-pool')]
            values=[predicted_color(p,entry['facelet']) for p in records]
            writer.writerow([entry['frame_id'],entry['facelet'],label.get('status','unlabelled'),label.get('color'),*values,
                             *[(p or {}).get('status','missing') for p in records]])
            if values[0]!=values[1]:differences.append((entry,label,values))
    # 差异贴纸逐页输出，保留原图局部与人工真值，便于回看。
    for page in range(0,len(differences),20):
        canvas=np.full((5*130,4*270,3),245,np.uint8)
        for offset,(entry,label,values) in enumerate(differences[page:page+20]):
            image=cv2.imread(str(store.directory/entry['image']))
            if image is None:raise ValueError('missing validation image')
            x,y,w,h=cv2.boundingRect(np.int32(entry['polygon']));crop=image[max(0,y):max(0,y+h),max(0,x):max(0,x+w)]
            xx=(offset%4)*270;yy=(offset//4)*130
            if crop.size:canvas[yy:yy+90,xx:xx+120]=cv2.resize(crop,(120,90))
            truth=label.get('color',label.get('status','unlabelled'))
            cv2.putText(canvas,f"f{entry['frame_id']} s{entry['facelet']}",(xx+125,yy+25),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1)
            cv2.putText(canvas,f'GT={truth}',(xx+125,yy+48),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1)
            cv2.putText(canvas,f'old={values[0]} new={values[1]}',(xx+5,yy+115),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
        if not cv2.imwrite(str(output/f'differences_{page//20:03d}.jpg'),canvas):raise OSError('difference write failed')
    write_json(output/'report.json',dict(results=results,video_sha256=cache.manifest['video_sha256'],
               geometry_fingerprint=fingerprint,validation_frames=frames,calibration_frames=selection['selected_frames'],
               palette_sha256=digest_file(pool_directory/'palette.json'),labels_sha256=digest_file(store.path),
               legacy_stats=str(legacy_stats) if legacy_stats else None,
               legacy_stats_sha256=digest_file(legacy_stats) if legacy_stats and Path(legacy_stats).exists() else None))
    def pct(value):return 'N/A' if value is None else f'{value:.2%}'
    lines=['# 颜色识别对照报告','',
           '同一视频、几何缓存和人工验证集。下表统计 D 原始输出；质量检查拒绝帧的已有颜色仍计入，缺失输出按 UNKNOWN。',
           '交付覆盖率把整帧拒绝也视为 UNKNOWN。看不清和投影错误单列，不纳入颜色准确率。','',
           '| 模式 | 已知颜色准确率 | 覆盖率 | 正确/全部 | 交付覆盖率 | 帧拒绝率 | D+检查耗时(s) |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in results.items():
        lines.append(f"| {name} | {pct(r['known_accuracy'])} | {pct(r['coverage'])} | {pct(r['correct_fraction'])} | {pct(r['delivered']['coverage'])} | {pct(r['frame_rejection_rate'])} | {r['seconds']:.3f} |")
    r=results['legacy'];lines+=['',f"人工可判断 {r['judgable']}，看不清 {r['unclear']}，投影错误 {r['projection_errors']}，未标注 {r['unlabelled']}。",'',
        '红橙互判计数、完整含 UNKNOWN 的混淆矩阵见 report.json / *_confusion.csv；逐样本结果见 samples.csv。',
        '若据本集合调参，请将其视为开发集，另取独立验证帧；小样本结果不能证明跨视频泛化。']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('video','geometry','pool-directory','validation','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--legacy-stats',help='旧D使用的马氏统计文件，应与基线运行一致',required=True)
    args=parser.parse_args()
    if not Path(args.legacy_stats).is_file():parser.error('--legacy-stats must exist')
    evaluate(args.video,args.geometry,args.pool_directory,args.validation,args.output,args.legacy_stats)

if __name__=='__main__':main()
