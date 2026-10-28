"""Result-collection safeguards only; no pose, observation or evaluation changes."""
import json,sys,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .common import dump

def progress_snapshot(path,value):
    path=Path(path);last=None
    for attempt in range(6):
        try: dump(path,value);return
        except OSError as error:
            last=repr(error);time.sleep(.025*(attempt+1))
    try:
        path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        return
    except OSError as error:
        last=repr(error)
    message=dict(completed=value.get('completed'),error=last,
        note='Status is advisory; durable results.jsonl remains authoritative')
    print('PROGRESS_WRITE_WARNING '+json.dumps(message),file=sys.stderr,flush=True)
    try:
        with (path.parent/'progress_write_warnings.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(message)+'\n')
    except OSError: pass

class CheckpointPool(ProcessPoolExecutor):
    def __exit__(self,kind,error,tb):
        if kind is None: return super().__exit__(kind,error,tb)
        traceback.print_exception(kind,error,tb,file=sys.stderr)
        for process in list((getattr(self,'_processes',None) or {}).values()):
            if process.is_alive(): process.terminate()
        self.shutdown(wait=True,cancel_futures=True)
        return False
