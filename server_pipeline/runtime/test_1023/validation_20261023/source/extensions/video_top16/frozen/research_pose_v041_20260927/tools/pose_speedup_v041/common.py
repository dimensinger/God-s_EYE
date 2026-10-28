from pathlib import Path
import json,itertools,os,time
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
WORK=Path(__file__).resolve().parents[2]
PARENT=WORK.parent/'handoff_20260910/rubiks-cube-perception'
RUN=WORK/'artifacts/pose_speedup_v041/20260927_run001'
CONFIG=Path(os.environ.get('POSE_V041_CONFIG',str(WORK/'configs/pose_speedup_v041/config.json')))
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    for attempt in range(10):
        try:
            tmp.replace(path);break
        except PermissionError:
            if attempt==9:raise
            time.sleep(.05*(attempt+1))
def status(phase,state,**kwargs):write(RUN/'STATUS.json',dict(phase=phase,state=state,**kwargs))
def require_review(phase):
    assert read(RUN/phase/'REVIEW.json')['result']=='PASS',phase
