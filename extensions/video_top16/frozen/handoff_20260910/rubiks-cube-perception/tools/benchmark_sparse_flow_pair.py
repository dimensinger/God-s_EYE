"""Alternate execution order on identical real frames and cached observations.

Component benchmark only; cached detector observations do not establish vision
latency or quality. Each timed branch includes conversion, LK and ingestion.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.perception.sparse_cube_tracker_round7 import CausalSparseCubeTracker, SparseTrackerConfig, SparseTrackPoint, _gray_uint8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(v):
    return {'count':len(v),'p50_ms':float(np.percentile(v,50)), 'p95_ms':float(np.percentile(v,95)), 'max_ms':float(max(v))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-summary',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    summary=json.loads(args.reference_summary.read_text())
    log=Path(summary['frame_log']['path'])
    if sha(log)!=summary['frame_log']['sha256'] or sha(args.manifest)!=summary['manifest_sha256']:
        raise ValueError('input hash mismatch')
    cached=[json.loads(l) for l in log.read_text().splitlines()]
    manifest=json.loads(args.manifest.read_text())
    frozen={str(p):sha(p) for p in [Path(__file__), ROOT/'core/perception/sparse_cube_tracker_round7.py']}
    protocol={'source_sha256':frozen, 'cache_sha256':sha(log), 'manifest_sha256':sha(args.manifest),
              'scope':'LK component only, original real frames and frozen detector measurements; decode and detector excluded',
              'order':'full then local on even frame index, local then full on odd; serial single OpenCV thread',
              'warmup_frames_per_video':10}
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    cv2.setNumThreads(1)
    results=[]
    with (args.output/'frames.jsonl').open('x') as f:
        for video in manifest['videos']:
            rows=[r for r in cached if r['video_id']==video['video_id']]
            path=ROOT/manifest['local_video_root']/video['local_relative_path']
            if sha(path)!=video['sha256']:raise ValueError('video hash mismatch')
            trackers={m:CausalSparseCubeTracker(SparseTrackerConfig(flow_region=m)) for m in ('full','local')}
            cap=cv2.VideoCapture(str(path))
            active=[]
            try:
                for i,row in enumerate(rows):
                    if i!=row['frame_index']:raise ValueError('expected continuous prefix')
                    ok,image=cap.read()
                    if not ok:raise ValueError('decode failure')
                    measurements=tuple(SparseTrackPoint(**point) for point in row['observed_points'])
                    rec={'video_id':video['video_id'],'frame_index':i,'timing_ms':{},'status':{},'attempted':{}}
                    for mode in (('full','local') if i%2==0 else ('local','full')):
                        tracker=trackers[mode]
                        start=time.perf_counter_ns()
                        gray=_gray_uint8(image)
                        flow=tracker.track(gray,row['timestamp_s']) if i else None
                        if len(measurements)>=4:
                            tracker.ingest_measurement(gray,row['timestamp_s'],measurements,replace_current=True)
                        rec['timing_ms'][mode]=(time.perf_counter_ns()-start)/1e6
                        rec['status'][mode]=flow.status if flow else 'NOT_RUN'
                        rec['attempted'][mode]=flow.attempted_count if flow else 0
                    rec['local_audit']=dict(trackers['local'].last_flow_audit)
                    f.write(json.dumps(rec)+'\n')
                    if i>=10 and rec['attempted']['full']>0:active.append(rec)
            finally:cap.release()
            results.append({'video_id':video['video_id'],'frames':len(rows),
                'full_active':stats([r['timing_ms']['full'] for r in active]),
                'local_same_frames':stats([r['timing_ms']['local'] for r in active]),
                'paired_saved_ms':stats([r['timing_ms']['full']-r['timing_ms']['local'] for r in active]),
                'status_differences':sum(r['status']['full']!=r['status']['local'] for r in active),
                'local_paths':dict(Counter(r['local_audit']['executed'] for r in active))})
            print(json.dumps(results[-1]),flush=True)
    if any(sha(p)!=h for p,h in frozen.items()):raise ValueError('source changed during run')
    (args.output/'summary.json').write_text(json.dumps({'scope':protocol['scope'],'videos':results,
        'protocol_sha256':sha(args.output/'protocol.json'),'frames_sha256':sha(args.output/'frames.jsonl')},indent=2))


if __name__=='__main__':main()
