"""Read-only audit of plotted polygons versus scored masks for scene 0103."""
import json
from pathlib import Path
import cv2
import numpy as np
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction
from tools.a192_pose_iou_validation.cubie_visibility import render_facelet_masks_with_cubie_depth
from core.metrics.facelet_geometry import render_facelet_regions
from tools.a192_pose_iou_validation.scene_generator import _build_mesh

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'artifacts/pose_joint_error_v1/20260922_run001'
OUT = RUN / 'figures/scene0103_area_audit'

def load(path, key):
    with path.open(encoding='utf-8') as f:
        return next(r for r in map(json.loads, f) if r['frame_key'] == key)

def raster(render, ident, shape):
    m = np.zeros(shape, np.uint8)
    for p in render.regions_by_physical_id[ident].polygons_xy:
        cv2.fillPoly(m, [np.rint(p).astype(np.int32)], 1)
    return m.astype(bool)

def areas(a, b):
    aa, bb, ii = int(a.sum()), int(b.sum()), int((a & b).sum())
    return dict(gt=aa, pred=bb, intersection=ii, union=aa+bb-ii,
                iou=ii/(aa+bb-ii) if aa+bb-ii else None)

def polygon_areas(a, b):
    aa = sum(abs(cv2.contourArea(np.asarray(p, np.float32))) for p in a)
    bb = sum(abs(cv2.contourArea(np.asarray(p, np.float32))) for p in b)
    ii = sum(float(cv2.intersectConvexConvex(np.asarray(p, np.float32),
                    np.asarray(q, np.float32))[0]) for p in a for q in b)
    return dict(gt=aa, pred=bb, intersection=ii, union=aa+bb-ii, iou=ii/(aa+bb-ii))

def exact_triangle_visibility(mask, geometry, ident, rv, tv, K, axis, t1, t2):
    """Independent depth check at native integer pixel positions, no vertex rounding."""
    rot=cv2.Rodrigues(np.asarray(rv,float).reshape(3))[0]
    tr=np.asarray(tv,float).reshape(3)
    mesh=_build_mesh(axis,t1,t2)
    camera=mesh.vertices @ rot.T+tr
    homogeneous=camera @ K.T
    xy=homogeneous[:,:2]/homogeneous[:,2:]
    ys,xs=np.nonzero(mask)
    samples=np.column_stack((xs,ys,np.ones(len(xs))))
    depth=np.full(len(xs),-np.inf)
    for indices in mesh.triangles:
        triangle=xy[indices];matrix=np.column_stack((triangle,np.ones(3)))
        if abs(np.linalg.det(matrix))<1e-12:continue
        inverse=np.linalg.inv(matrix)
        weights=samples @ inverse
        inside=np.all(weights>=-1e-9,axis=1)
        values=weights @ (1/camera[indices,2])
        depth[inside]=np.maximum(depth[inside],values[inside])
    cp=np.asarray(geometry.corners_model[ident])@rot.T+tr
    hp=cp@K.T;fp=hp[:,:2]/hp[:,2:]
    plane=np.linalg.solve(np.column_stack((fp[:3],np.ones(3))),1/cp[:3,2])
    keep=samples@plane>=depth-2e-7
    result=np.zeros_like(mask);result[ys[keep],xs[keep]]=True
    return result

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report=[]
    for g, index, gid, pid in [('L',6,17,29),('LM',8,44,15)]:
        key=f'development:0103:{g}'
        scene=scene_from_gt(load(RUN/f'p2/development/{g}/hidden_gt.jsonl',key)['scene'])
        c=load(RUN/f'p3/B0_{g}/predictions.jsonl',key)['candidates'][index]
        geom,pr=render_prediction(scene,c)
        gp=scene.gt_render.regions_by_physical_id[gid].polygons_xy
        pp=pr.regions_by_physical_id[pid].polygons_xy
        item=dict(group=g, candidate_id=c['candidate_id'],gt_id=gid,pred_id=pid,
                  gt_angle=scene.gt_render.regions_by_physical_id[gid].view_angle_deg,
                  continuous_plotted_polygons=polygon_areas(gp,pp),scales=[])
        for scale in [1,2,4]:
            K=scene.K.copy();K[:2]*=scale
            gr=render_facelet_regions(scene.gt_geometry,camera_matrix=K,
                rotation_model_to_camera=cv2.Rodrigues(scene.rvec_gt)[0],
                translation_model_to_camera=scene.tvec_gt,
                image_size=(scene.width*scale,scene.height*scale))
            geom,pr=render_prediction(scene,c,scale=scale)
            gm=render_facelet_masks_with_cubie_depth(scene,scene.gt_geometry,gr,
                scene.rvec_gt,scene.tvec_gt,K,scale=scale,active_axis=scene.axis,
                positive_layer_angle_deg=scene.theta1_deg,negative_layer_angle_deg=scene.theta2_deg)[gid]
            pm=render_facelet_masks_with_cubie_depth(scene,geom,pr,
                np.asarray(c['rvec']),np.asarray(c['tvec']),K,scale=scale,active_axis=c['axis'],
                positive_layer_angle_deg=c['theta1_deg'],negative_layer_angle_deg=c['theta2_deg'])[pid]
            ga=raster(gr,gid,gm.shape);pa=raster(pr,pid,pm.shape)
            item['scales'].append(dict(scale=scale,before_depth=areas(ga,pa),
                scored_after_depth=areas(gm,pm),gt_removed=int((ga & ~gm).sum()),
                pred_removed=int((pa & ~pm).sum())))
            if scale==1:
                eg=exact_triangle_visibility(ga,scene.gt_geometry,gid,scene.rvec_gt,
                    scene.tvec_gt,K,scene.axis,scene.theta1_deg,scene.theta2_deg)
                ep=exact_triangle_visibility(pa,geom,pid,c['rvec'],c['tvec'],K,
                    c['axis'],c['theta1_deg'],c['theta2_deg'])
                item['independent_native_depth']=dict(areas=areas(eg,ep),
                    gt_removed=int((ga & ~eg).sum()),pred_removed=int((pa & ~ep).sum()),
                    gt_old_rejected_new_kept=int((~gm & eg).sum()),
                    pred_old_rejected_new_kept=int((~pm & ep).sum()))
                y,x=np.nonzero(ga|pa);x0=max(0,int(x.min())-4);x1=int(x.max())+5
                y0=max(0,int(y.min())-4);y1=int(y.max())+5
                np.savez(OUT/f'{g}_masks.npz',gt_before=ga[y0:y1,x0:x1],
                    pred_before=pa[y0:y1,x0:x1],gt_after=gm[y0:y1,x0:x1],
                    pred_after=pm[y0:y1,x0:x1],origin=np.array([x0,y0]))
        report.append(item)
        print(json.dumps(item),flush=True)
    (OUT/'area_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__': main()
