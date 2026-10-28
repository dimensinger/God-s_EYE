import json
from pathlib import Path
import numpy as np,cv2
P=Path(__file__).resolve().parent;r=json.loads((P/'real_check.json').read_text());base=P/'projects/13p24_review/frames/0/revisions'
a=base/r['baseline']['job'];b=base/r['edited']['job'];ia=json.loads((a/'input.json').read_text());ib=json.loads((b/'input.json').read_text())
delta=(np.array(ib['record']['points'][0]['xy_full'])-ia['record']['points'][0]['xy_full']).tolist()
pixels=int(np.count_nonzero(cv2.imread(str(a/'mask.png'),0)!=cv2.imread(str(b/'mask.png'),0)))
assert delta[0]!=0 and delta[1]==0 and pixels>0
report=dict(native_point_delta=delta,changed_mask_pixels=pixels,baseline_pose_candidates=len(r['baseline']['candidates']),edited_pose_candidates=len(r['edited']['candidates']),baseline_seconds=r['baseline']['total_seconds'],edited_seconds=r['edited']['total_seconds'])
(P/'input_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
