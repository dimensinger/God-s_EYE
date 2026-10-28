from __future__ import print_function
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def conf_bin(x):
    if x < .5: return 0
    if x < .75: return 1
    return 2


def cov_huber(items, delta=3.0):
    e = np.asarray([np.asarray(r["residual_roi_norm"], float) * 320.0 for r in items], float)
    n = np.linalg.norm(e, axis=1)
    w = np.minimum(1.0, delta / np.maximum(n, 1e-12))
    c = np.einsum("n,ni,nj->ij", w, e, e) / max(float(w.sum()), 1.0)
    c += np.eye(2) * 1e-4
    return (c + c.T) / 2


def clamp(value, parent):
    pe, pv = np.linalg.eigh(parent)
    pe = np.maximum(pe, 1e-8)
    root = pv.dot(np.diag(np.sqrt(pe)))
    invroot = np.diag(1/np.sqrt(pe)).dot(pv.T)
    w = invroot.dot(value).dot(invroot.T)
    e, v = np.linalg.eigh((w+w.T)/2)
    e = np.clip(e, .25, 4.0)
    out = root.dot(v).dot(np.diag(e)).dot(v.T).dot(root.T)
    return (out+out.T)/2


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--root",required=True); ap.add_argument("--run-id",default="20260922_run001")
    a=ap.parse_args(); root=Path(a.root); run=root/"artifacts/pose_joint_error_v1"/a.run_id
    allr=rows(run/"p1/point_error_bank.jsonl")
    matched=[r for r in allr if r.get("split")=="calibration" and r["event_type"]=="MATCHED_20PX"
             and r.get("residual_roi_norm") is not None and r.get("confidence") is not None]
    out={"unit":"ROI320 pixels","mean":[0.0,0.0],"class_only":{},"class_confidence":{}}
    for kind in ("center","vertex"):
        base=[r for r in matched if r["kind"]==kind]
        pc=cov_huber(base); out["class_only"][kind]={"covariance":pc.tolist(),"n":len(base),"videos":len(set(str(r["video_id"]) for r in base))}
        for b in range(3):
            sub=[r for r in base if conf_bin(float(r["confidence"]))==b]
            videos=len(set(str(r["video_id"]) for r in sub))
            key="%s/c%d"%(kind,b)
            if len(sub)<100 or videos<3:
                c=pc; fallback=True
            else:
                raw=cov_huber(sub); alpha=len(sub)/(len(sub)+100.0); c=clamp(alpha*raw+(1-alpha)*pc,pc); fallback=False
            out["class_confidence"][key]={"covariance":c.tolist(),"n":len(sub),"videos":videos,"fallback":fallback}
    target=run/"p4/error_scale.json"; target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:{x:v["n"] for x,v in out[k].items()} for k in ("class_only","class_confidence")}))


if __name__=="__main__": main()
