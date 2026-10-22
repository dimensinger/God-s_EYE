"""事后中心蓝绿替换敏感性检查；不修改观测或搜索输出，不作为真值验证。"""
import json,numpy as np
from pathlib import Path
from experiments.red_orange_ambiguity.run import orientations,mask
p=Path('output/img2251_test_20261022/non_ro_area_experiment');trace=json.loads((p/'diagnostic_trace.json').read_text());out=[]
for f,i in [(241,22),(476,40),(522,40)]:
 d=trace[str(f)];raw=d['body_colors'].copy();old=raw[i];assert old in (2,3);raw[i]=5-old;opts=orientations(raw);state=np.array(d['engine_state']);errs=[int(mask(state,t).sum()) for t in opts]
 out.append(dict(frame=f,center_body_index=i,original=old,replacement=raw[i],original_residual=d['trace']['mismatches'],counterfactual_min_residual=min(errs) if errs else None,orientation_candidates=len(opts)))
(p/'center_counterfactual.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
