import hashlib
import itertools
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'artifacts/pose_speedup_v031/20260926_run001'
PREVIOUS=ROOT/'artifacts/pose_speedup_v032/20260926_run001'
RUN=ROOT/'artifacts/pose_speedup_v0321/20260926_run001'
CHECKPOINT=OLD/'phase04/C1/selected_by_quality.pt'
TUNE=OLD/'phase03/tune256'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)

def rows(path,limit=None):
    with Path(path).open(encoding='utf-8') as stream:
        iterator=stream if limit is None else itertools.islice(stream,limit)
        return [json.loads(line) for line in iterator if line.strip()]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_parent():
    versions=read(PREVIOUS/'phase00/baseline_manifest.json')['source_versions']
    for rel,expected in versions.items():
        if digest(ROOT/rel)!=expected:raise RuntimeError('Parent changed: '+rel)
    return versions

def signature(prediction):
    result=dict(prediction);result.pop('timings',None)
    return result
