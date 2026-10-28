"""核验监督标签、来源计数与文件摘要，输出每视频覆盖率。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from .data import CENTER_COLORS
from core.pipeline.geometry_cache import digest_file,write_json

def audit(root):
    data=json.loads((root/'dataset.json').read_text())
    assert data['complete']
    rows=data['samples'];attempts=[json.loads(line) for line in (root/'audit.jsonl').read_text().splitlines()]
    ids=set(); hashes=[]
    for row in rows:
        assert row['id'] not in ids;ids.add(row['id'])
        labels=np.asarray(row['labels']);assert labels.shape==(54,) and set(labels)<=set([0,1,2,3,4,5,7])
        assert int((labels!=7).sum())==row['known']
        for i,color in zip([4,13,22,31,40,49],CENTER_COLORS):assert labels[i] in [7,color]
        assert digest_file(root/row['image'])==row['image_sha256']
        hashes.append(row['image_sha256'])
    for source in data['sources']:assert digest_file(source['video'])==source['sha256']
    summary={}
    for video in sorted({r['video'] for r in attempts}):
        selected=[r for r in rows if r['video']==video]
        counts=Counter(r['reason'] for r in attempts if r['video']==video)
        assert len(selected)==counts['accepted']
        summary[video]=dict(attempts=sum(counts.values()),accepted=len(selected),reasons=dict(counts),
                           known_facelets=sum(r['known'] for r in selected),
                           mean_known=float(np.mean([r['known'] for r in selected])),
                           labels_per_color=dict(Counter(str(v) for r in selected for v in r['labels'])))
    result=dict(samples=len(rows),unique_input_hashes=len(set(hashes)),sources_verified=True,canonical_centers_verified=True,videos=summary)
    write_json(root/'verification.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',type=Path)
    audit(p.parse_args().dataset)
