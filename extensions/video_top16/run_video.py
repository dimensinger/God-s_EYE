"""CPU video -> single decode -> ROI AFE10 -> keypoints -> Top16 JSONL.

Run as a standalone process, keeping frozen geometry imports isolated from host core.
"""
import os,time
START=time.perf_counter()
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,json
from pathlib import Path
import numpy as np
import cv2,torch
from threadpoolctl import threadpool_limits
from frontend import Frontend,native_observation
from pose_runtime import PoseRuntime
from streaming_pipeline import SingleReadStream
from afe_incremental import IncrementalAFE
from worker import encode

def stat(x):
    a=np.asarray(x,float)
    return dict(n=len(a),total_s=float(a.sum()/1000),mean_ms=float(a.mean()),p95_ms=float(np.percentile(a,95))) if len(a) else dict(n=0,total_s=0.)

def read_camera(path):
    body=json.loads(Path(path).read_text(encoding='utf-8-sig'));K=np.asarray(body['K'],float)
    if K.shape!=(3,3) or not np.isfinite(K).all() or K[0,0]<=0 or K[1,1]<=0 or not np.allclose(K[2],[0,0,1]) or K[0,1]!=0 or K[1,0]!=0:raise ValueError('Expected finite positive-focal zero-skew camera K')
    if np.any(np.asarray(body.get('distortion_coefficients',[0.]*5))!=0):raise ValueError('Undistort the source first')
    if len(body.get('image_size',[]))!=2:raise ValueError('camera JSON requires image_size=[width,height]')
    return body,K

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--video',required=True,type=Path);p.add_argument('--camera-json',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--minimum-distance',type=float,choices=[2.,5.],default=5.,help='5=baseline;2=experimental refinement only, library stays5..20')
    p.add_argument('--gray-mode',choices=['native','opencv'],default='native',help='native reproduces measured Windows AFE; opencv is explicit non-identical portable fallback')
    args=p.parse_args();out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    if (out/'predictions.jsonl').exists():raise RuntimeError('Use a new output directory')
    camera,K=read_camera(args.camera_json);cv2.setNumThreads(1);torch.set_num_threads(1)
    front=Frontend();pose=PoseRuntime(args.minimum_distance);stream=SingleReadStream(args.video,front.locator,afe=IncrementalAFE(args.gray_mode))
    if [stream.first.shape[1],stream.first.shape[0]]!=camera['image_size']:stream.close();raise ValueError('Camera resolution does not match video')
    front.locator.prepare([stream.first]);source=dict(frame_key='warmup',frame_index=0,timestamp_s=0.,image_size=camera['image_size'])
    for _ in range(5):
        record,_=front.detect(stream.first,source);pose.infer(native_observation(record,K))
    startup=time.perf_counter()-START
    timings={k:[] for k in ('point_preprocess_ms','point_infer_ms','point_postprocess_ms','extra_locator_ms','pose_select_ms','pose_adjust_ms','pose_other_ms','selected_total_ms','save_ms')}
    errors=0;counts=[];begin=time.perf_counter()
    try:
        with (out/'predictions.jsonl').open('w',encoding='utf8') as handle:
            for frame,roi,afe in stream:
                tick=time.perf_counter();src={k:v for k,v in frame.items() if k!='image'};src['frame_key']=f"frame_{frame['frame_index']:06d}"
                try:
                    record,tm=front.reuse(frame['image'],roi,src);obs=native_observation(record,K)
                    ptick=time.perf_counter();pred,selection,internal=pose.infer(obs);pose_ms=(time.perf_counter()-ptick)*1000
                    tm.update(extra_locator_ms=tm.pop('locator_ms',0.),pose_select_ms=internal['select_ms'],pose_adjust_ms=internal['adjust_ms'],pose_other_ms=pose_ms-internal['select_ms']-internal['adjust_ms'],selected_total_ms=(time.perf_counter()-tick)*1000)
                    item=dict(record=record,prediction=pred,selection=selection,timing=tm,afe=afe,status=pred['status'])
                    for key in timings:
                        if key!='save_ms':timings[key].append(tm.get(key,0.))
                except Exception:
                    import traceback
                    errors+=1;item=dict(record=src,status='ERROR',error=traceback.format_exc(),prediction={'candidates':[]})
                counts.append(len(item['prediction']['candidates']));t=time.perf_counter();handle.write(json.dumps(item,default=encode)+'\n');handle.flush();timings['save_ms'].append((time.perf_counter()-t)*1000)
                if len(counts)%50==0:print(f'{len(counts)} selected frames complete',flush=True)
    finally:stream.close()
    elapsed=time.perf_counter()-begin;duration=stream.n/stream.fps
    timings.update(decode_ms=stream.decode_ms[1:],anchor_locator_ms=stream.locator_ms,afe_crop_ms=stream.crop_ms,afe_ms=stream.afe_ms)
    summary=dict(stream.summary(),video_duration_seconds=duration,processing_seconds=elapsed,startup_and_warmup_seconds=startup,cold_seconds=time.perf_counter()-START,processing_video_ratio=elapsed/duration,
        full_top16=sum(n==16 for n in counts),errors=errors,candidate_count_distribution={str(n):counts.count(n) for n in set(counts)},selected_frame_indices=stream.selected,
        stages={k:stat(v) for k,v in timings.items()},config=dict(K=K,image_size=camera['image_size'],minimum_distance=args.minimum_distance,library_range=[5,20],top_k=16,afe_threshold_px=10,afe_size=128,anchor_stride_frames=6,gray_mode=args.gray_mode),
        notes=['No pose GT; output count is not accuracy','first decode included in startup','per-stage p95 cannot be summed','up to5/fps seconds future-anchor interpolation delay','selected_total includes its pose/keypoint children'])
    (out/'summary.json').write_text(json.dumps(summary,default=encode,indent=2),encoding='utf8')
    (out/'anchors.json').write_text(json.dumps(stream.anchors,default=encode),encoding='utf8')
    print(json.dumps({k:summary[k] for k in ('processing_seconds','cold_seconds','full_top16','errors','processing_video_ratio')}))
    if errors:raise SystemExit(1)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
