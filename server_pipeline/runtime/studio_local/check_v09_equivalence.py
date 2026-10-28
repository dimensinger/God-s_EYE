"""Compare v0.9 against frozen v0.8, including every AFE decision and top-16 pose."""
import sys,json,hashlib
from pathlib import Path
import cv2,numpy as np
a,b,out=map(Path,sys.argv[1:4])
load=lambda p:json.loads(p.read_text())
ra=load(a/'review.json')['frames'];rb=load(b/'review.json')['frames']
assert [f['id'] for f in ra]==[f['id'] for f in rb]
assert load(a/'camera_estimate.json')['K']==load(b/'camera_estimate.json')['K']
afe_a=[json.loads(line) for line in (a/'afe.jsonl').read_text().splitlines()];afe_b=[json.loads(line) for line in (b/'afe.jsonl').read_text().splitlines()];assert afe_a==afe_b
report=dict(frames=len(ra),identical_afe_and_coarse_frames=len(afe_a),identical_all_pose_candidates=0,identical_rgb=0,identical_masks=0,identical_points_and_boxes=0,
            identical_top1_pose=0,identical_colors=0,max_probability_difference=0.,intrinsics_identical=True)
for x,y in zip(ra,rb):
    pa=a/f"frames/{x['id']}";pb=b/f"frames/{y['id']}"
    assert hashlib.sha256((pa/'rgb.png').read_bytes()).digest()==hashlib.sha256((pb/'rgb.png').read_bytes()).digest()
    report['identical_rgb']+=1
    assert np.array_equal(cv2.imread(str(pa/'original_mask.png'),0),cv2.imread(str(pb/'original_mask.png'),0))
    report['identical_masks']+=1
    ca=load(pa/'automatic.json')['record'];cb=load(pb/'automatic.json')['record'];assert ca==cb
    report['identical_points_and_boxes']+=1
    assert bool(x.get('actualResult'))==bool(y.get('actualResult'))
    if not x.get('actualResult'):continue
    pa=pa/'revisions'/x['actualResult']['job'];pb=pb/'revisions'/y['actualResult']['job']
    ca=load(pa/'pose.json')['result']['prediction']['candidates'][0];cb=load(pb/'pose.json')['result']['prediction']['candidates'][0]
    assert ca==cb;report['identical_top1_pose']+=1
    ca=load(pa/'pose.json')['result']['prediction']['candidates'];cb=load(pb/'pose.json')['result']['prediction']['candidates'];assert ca==cb;report['identical_all_pose_candidates']+=len(ca)
    assert x['colors']==y['colors'];report['identical_colors']+=54
    ca=load(pa/'color.json');cb=load(pb/'color.json')
    delta=np.max(np.abs(np.asarray(ca['raw_probabilities'])-cb['raw_probabilities']))
    assert delta==0
    report['max_probability_difference']=max(report['max_probability_difference'],float(delta))
old=load(a/'search_result.json');new=load(b/'search_result.json')
assert old['candidates']==new['candidates'];report['identical_search_candidates']=len(old['candidates'])
def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items() if k!='time'}
    if isinstance(value,list):return [clean(v) for v in value]
    return value
assert clean(old)==clean(new);report['search_identical_except_time']=True
out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2));print(json.dumps(report))
