"""One GPU owner; grouped transfers preserve each frame's original forward shape."""
import os,sys,time,json,hashlib,select
from pathlib import Path
from multiprocessing.connection import Listener
os.environ.pop('GODSEYE_COLOR_BROKER',None)
import backend as B
import numpy as np
import torch
from extensions.latest.context_a import LocalPredictor

predictor=LocalPredictor(B.MODEL,expected_sha256=hashlib.sha256(B.MODEL.read_bytes()).hexdigest())
listener=Listener(sys.argv[1],family='AF_UNIX');connections=[];calls=groups=patches=0;network_seconds=0.;running=True
try:
    while running:
        pending=[];deadline=None
        while not pending or time.perf_counter()<deadline:
            handles=[listener._listener._socket]+connections
            ready,_,_=select.select(handles,[],[],None if not pending else max(0,deadline-time.perf_counter()))
            if not ready:break
            for handle in ready:
                if handle is listener._listener._socket:connections.append(listener.accept());continue
                try:message=handle.recv()
                except EOFError:connections.remove(handle);handle.close();continue
                if isinstance(message,dict) and message.get('close'):running=False;break
                pending.append((handle,np.ascontiguousarray(message,dtype=np.float32)))
                if deadline is None:deadline=time.perf_counter()+.002
            if not running:break
        if not pending:continue
        tick=time.perf_counter();arrays=[x for _,x in pending]
        with torch.inference_mode():
            tensor=torch.from_numpy(np.concatenate(arrays)).to('cuda');probabilities=[];offset=0
            for array in arrays:
                probabilities.append(predictor.model(tensor[offset:offset+len(array)]).softmax(1));offset+=len(array)
            output=torch.cat(probabilities).cpu().numpy()
        network_seconds+=time.perf_counter()-tick;groups+=1;calls+=len(pending);patches+=len(output);offset=0
        for handle,array in pending:handle.send(output[offset:offset+len(array)]);offset+=len(array)
finally:
    for connection in connections:connection.close()
    listener.close();Path(sys.argv[2]).write_text(json.dumps(dict(calls=calls,groups=groups,patches=patches,network_seconds=network_seconds,mode='grouped_transfer_independent_frame_forward'),indent=2))
