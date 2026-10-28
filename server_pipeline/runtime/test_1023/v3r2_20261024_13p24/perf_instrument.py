import json,time

def instrument_backend(backend,output):
    original=backend.request
    def request(command,**kw):
        t=time.perf_counter();r=original(command,**kw);elapsed=time.perf_counter()-t
        with (output/'backend_profile.jsonl').open('a') as f:
            f.write(json.dumps(dict(command=command,frame=(kw.get('record') or {}).get('frame_key',kw.get('frame_key')),wall_seconds=elapsed,worker_pose_timing=r.get('pose_timing')))+'\n')
        return r
    backend.request=request

def instrument_segmenter(segmenter,output):
    original=segmenter.process_batch
    def batch(observations):
        t=time.perf_counter();r=original(observations);elapsed=time.perf_counter()-t
        results=getattr(segmenter._model.predictor,'results',[]) or []
        with (output/'segmenter_profile.jsonl').open('a') as f:
            f.write(json.dumps(dict(frames=[o.frame_id for o in observations],wall_seconds=elapsed,speed_ms=[getattr(q,'speed',{}) for q in results]))+'\n')
        return r
    segmenter.process_batch=batch
