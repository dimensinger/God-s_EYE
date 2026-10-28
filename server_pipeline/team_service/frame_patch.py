"""Versioned per-frame updates, with an atomic compatible review.json snapshot."""
import copy,hashlib,json,os,re,uuid
from pathlib import Path

class Conflict(ValueError):
    def __init__(self,frames):self.frames=frames;super().__init__('这些帧已有其他修改，未覆盖：'+', '.join(map(str,frames)))

def clean(frame):
    value=copy.deepcopy(frame);value.pop('liveCandidates',None)
    if value.get('actualResult'):value['actualResult'].pop('candidates',None)
    if value.get('discarded'):value.update(approved={k:False for k in ('bbox','points','mask','color')},poseConfirmed=False,colorReviewed=[],passedAt=None)
    return value

def version(frame):
    return hashlib.sha256(json.dumps(clean(frame),ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def versions(review):return {str(f['id']):version(f) for f in review['frames']}

def apply(path,payload):
    """Caller must hold the same lock as the legacy full-save endpoint."""
    path=Path(path);raw=path.read_bytes();review=json.loads(raw)
    if payload.get('project_id')!=review.get('project_id'):raise ValueError('项目编号不匹配')
    patches=payload.get('frames');frames={f['id']:f for f in review['frames']}
    if not isinstance(patches,list) or len(patches)>len(frames):raise ValueError('帧更新列表无效')
    changes={};seen=set();conflicts=[];result_versions={}
    for patch in patches:
        fid=patch.get('id');expected=patch.get('expected');value=patch.get('frame')
        if type(fid) is not int or fid not in frames or fid in seen:raise ValueError('重复或未知帧编号')
        if not isinstance(value,dict) or type(value.get('id')) is not int or value['id']!=fid:raise ValueError('帧内容编号不匹配')
        if not isinstance(expected,str) or not re.fullmatch('[a-f0-9]{64}',expected):raise ValueError('缺少帧版本，不能安全覆盖')
        seen.add(fid);current=version(frames[fid]);desired=version(value)
        # Identical retry is safe, including a previous successful save whose reply was lost.
        if current!=expected and current!=desired:conflicts.append(fid)
        if current!=desired:changes[fid]=clean(value)
        result_versions[str(fid)]=desired
    if conflicts:raise Conflict(conflicts)
    cursor=payload.get('current',review.get('current',0))
    if type(cursor) is not int or not 0<=cursor<max(1,len(frames)):raise ValueError('当前帧序号无效')
    if changes or cursor!=review.get('current'):
        backup=path.with_name('review.before_incremental.json')
        if not backup.exists():
            with backup.open('xb') as f:f.write(raw)
        review['frames']=[changes.get(f['id'],f) for f in review['frames']];review['current']=cursor
        for key in ('_frame_versions','_server_revision','_local_pending','_remote_conflict','_dirty_frame_ids'):review.pop(key,None)
        temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
        raw=json.dumps(review,ensure_ascii=False,indent=2,allow_nan=False).encode()
        with temp.open('wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    return dict(saved=True,revision=hashlib.sha256(raw).hexdigest(),frame_versions=result_versions,changed_frames=list(changes),incremental=True)
