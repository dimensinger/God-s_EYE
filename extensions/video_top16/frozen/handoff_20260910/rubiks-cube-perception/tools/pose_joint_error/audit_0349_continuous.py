"""Independent OpenCV continuous polygon intersection check of frame 0349."""
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from core.metrics.facelet_geometry import polygon_regions_iou, _subtract_convex
from tools.pose_joint_error.reevaluate_continuous_iou import RUN, read_jsonl
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction

def main():
    key='confirmation:0349:J_empirical_v1'
    def get(path): return next(r for r in read_jsonl(path) if r['frame_key']==key)
    scene=scene_from_gt(get(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')['scene'])
    row=get(RUN/'p6/judge_continuous_iou_all16_v2/rows.jsonl')
    best=max(row['candidates'],key=lambda r:r['min_iou'] or 0)
    c=next(c for c in get(RUN/'p6/solve_B0/predictions.jsonl')['candidates'] if c['candidate_id']==best['candidate_id'])
    _,pr=render_prediction(scene,c)
    worst=min(best['pairs'],key=lambda p:p['iou'])
    g=scene.gt_render.regions_by_physical_id[worst['gt_id']]
    p=pr.regions_by_physical_id[worst['pred_id']]
    a=polygon_regions_iou(g,p)
    origin=np.vstack(g.polygons_xy+p.polygons_xy).mean(axis=0)
    def independent(scale):
        gs=[np.asarray((x-origin)*scale,np.float32) for x in g.polygons_xy]
        ps=[np.asarray((x-origin)*scale,np.float32) for x in p.polygons_xy]
        ga=sum(cv2.contourArea(x) for x in gs)/scale**2
        pa=sum(cv2.contourArea(x) for x in ps)/scale**2
        inter=sum(cv2.intersectConvexConvex(x,y)[0] for x in gs for y in ps)/scale**2
        return dict(gt_area=ga,pred_area=pa,intersection=inter,union=ga+pa-inter,iou=inter/(ga+pa-inter))
    result=dict(frame_key=key,candidate_id=c['candidate_id'],rank=c['rank'],worst=worst,
        gt_angle=g.view_angle_deg,pred_angle=p.view_angle_deg,
        gt_area=g.area_px2,pred_area=p.area_px2,intersection=a.intersection_area_px2,
        union=a.union_area_px2,iou=a.iou,gt_coverage=a.intersection_area_px2/g.area_px2,
        pred_coverage=a.intersection_area_px2/p.area_px2,
        independent_cv2={str(s):independent(s) for s in [1,10,100]},
        pairs_below_threshold=[x for x in best['pairs'] if x['iou']<=.75],
        gt_polygons=[x.tolist() for x in g.polygons_xy],pred_polygons=[x.tolist() for x in p.polygons_xy])
    out=RUN/'figures/scene0349_continuous_audit';out.mkdir(exist_ok=True)
    (out/'area_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    # Disjoint difference pieces; solid fills prevent alpha mixing from obscuring disagreement.
    def difference(subjects,clips):
        parts=list(subjects)
        for clip in clips: parts=[piece for subject in parts for piece in _subtract_convex(subject,clip)]
        return parts
    both=[]
    for x in g.polygons_xy:
        for y in p.polygons_xy:
            area, poly=cv2.intersectConvexConvex(np.asarray(x-origin,np.float32),np.asarray(y-origin,np.float32))
            if area>0: both.append(poly.reshape(-1,2).astype(float)+origin)
    onlyg=difference(g.polygons_xy,p.polygons_xy)
    onlyp=difference(p.polygons_xy,g.polygons_xy)
    xy=np.vstack(g.polygons_xy+p.polygons_xy);lo=xy.min(0);hi=xy.max(0);pad=max(hi-lo)*.06
    fig,axes=plt.subplots(1,3,figsize=(12,7),layout='constrained')
    panels=[('GT only',[(g.polygons_xy,'#0072B2')]),('Prediction only',[(p.polygons_xy,'#D55E00')]),('Overlap and disagreement',[(both,'#999999'),(onlyg,'#0072B2'),(onlyp,'#D55E00')])]
    for ax,(title,layers) in zip(axes,panels):
        for pieces,color in layers:
            for piece in pieces: ax.add_patch(Polygon(piece,facecolor=color,edgecolor='none'))
        ax.set(xlim=(lo[0]-pad,hi[0]+pad),ylim=(hi[1]+pad,lo[1]-pad),title=title)
        ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle(f'0349: worst facelet, continuous area IoU = {a.iou:.6f}\nGT angle = {g.view_angle_deg:.3f} degrees (exempt only at >= 80)',fontsize=14)
    fig.supxlabel(f'Gray = intersection ({a.intersection_area_px2:.3f})   Blue = GT only ({g.area_px2-a.intersection_area_px2:.3f})   Orange = prediction only ({p.area_px2-a.intersection_area_px2:.3f})\nIoU = intersection / union; areas in squared image-coordinate units',fontsize=10)
    fig.savefig(out/'area_explanation.png',dpi=180);plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if 'polygons' not in k},indent=2))

if __name__=='__main__':main()
