"""Report numerical drift without changing inference parameters or labels."""
import sys,json,hashlib,collections
from pathlib import Path
import cv2,numpy as np
a,b=map(Path,sys.argv[1:3]);ra=json.loads((a/'review.json').read_text())['frames'];rb=json.loads((b/'review.json').read_text())['frames'];assert [f['id'] for f in ra]==[f['id'] for f in rb]
report=dict(frames=len(ra),same_rgb_files=0,identical_masks=0,min_mask_iou=1.,same_point_counts=0,max_bbox_difference_px=0.,max_point_difference_px=0.,successful_a=0,successful_b=0,raw_color_slots_equal=0,raw_color_slots_compared=0,changed_color_frames=[])
for f,g in zip(ra,rb):
 pa=a/f"frames/{f['id']}";pb=b/f"frames/{g['id']}"
 report['same_rgb_files']+=hashlib.sha256((pa/'rgb.png').read_bytes()).digest()==hashlib.sha256((pb/'rgb.png').read_bytes()).digest()
 x=cv2.imread(str(pa/'original_mask.png'),0)>0;y=cv2.imread(str(pb/'original_mask.png'),0)>0
 report['identical_masks']+=bool(np.array_equal(x,y));union=np.count_nonzero(x|y);report['min_mask_iou']=min(report['min_mask_iou'],float(np.count_nonzero(x&y)/union) if union else 1.)
 x=json.loads((pa/'automatic.json').read_text())['record'];y=json.loads((pb/'automatic.json').read_text())['record']
 report['max_bbox_difference_px']=max(report['max_bbox_difference_px'],float(np.max(np.abs(np.array(x['locator_box_xyxy'])-y['locator_box_xyxy']))))
 if len(x['points'])==len(y['points']):
  report['same_point_counts']+=1
  for p,q in zip(x['points'],y['points']):report['max_point_difference_px']=max(report['max_point_difference_px'],float(np.linalg.norm(np.array(p['xy_full'])-q['xy_full'])))
 report['successful_a']+=bool(f.get('actualResult'));report['successful_b']+=bool(g.get('actualResult'))
 if f.get('actualResult') and g.get('actualResult'):
  n=sum(f['colors'].get(str(i),'?')==g['colors'].get(str(i),'?') for i in range(54));report['raw_color_slots_equal']+=n;report['raw_color_slots_compared']+=54
  if n!=54:report['changed_color_frames'].append(dict(frame=f['id'],different_slots=54-n))
report['note']='Raw color slots depend on selected pose; differences are not automatically color-model mistakes.'
output=Path(__file__).parent/'runtime/project_comparison.json';output.write_text(json.dumps(report,indent=2));print(json.dumps(report))
