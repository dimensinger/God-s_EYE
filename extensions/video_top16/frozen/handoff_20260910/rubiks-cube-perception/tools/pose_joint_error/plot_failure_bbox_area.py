"""Signed area differences of full continuous projected cube bounding boxes."""
import csv
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core.metrics.facelet_geometry import build_facelet_geometry
from tools.pose_joint_error.reevaluate_continuous_iou import RUN, read_jsonl
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import output_turn

def bbox(geometry,rv,tv,K):
    points=geometry.corners_model.reshape(-1,3)
    camera=points@cv2.Rodrigues(np.asarray(rv,dtype=float).reshape(3))[0].T+np.asarray(tv).reshape(3)
    if not np.isfinite(camera).all() or np.any(camera[:,2]<=0):raise ValueError('Invalid projection depth')
    h=camera@K.T;xy=h[:,:2]/h[:,2:]
    lo=xy.min(0);hi=xy.max(0)
    return [*lo.tolist(),*hi.tolist()],float(np.prod(hi-lo))

def main():
    out=RUN/'figures/failure_bbox_area_histogram';out.mkdir(exist_ok=True)
    manifest=json.loads((RUN/'figures/continuous_top16_failures_v1/manifest.json').read_text(encoding='utf-8'))
    gt={r['frame_key']:r for r in read_jsonl(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')}
    pred={r['frame_key']:r for r in read_jsonl(RUN/'p6/solve_B0/predictions.jsonl')}
    records=[]
    for item in manifest:
        key=item['frame_key'];scene=scene_from_gt(gt[key]['scene'])
        gb,ga=bbox(scene.gt_geometry,scene.rvec_gt,scene.tvec_gt,scene.K)
        row=dict(frame_key=key,candidate_id=item['best_candidate_id'],rank=item['best_candidate_rank'],gt_bbox=gb,gt_area=ga,pred_bbox=None,pred_area=None,area_difference=None,area_ratio=None,relative_difference_percent=None)
        if row['candidate_id'] is not None:
            c=next(c for c in pred[key]['candidates'] if c['candidate_id']==row['candidate_id'])
            axis,t1,t2=output_turn(c)
            geom=build_facelet_geometry(scene.physical_to_slot,active_axis=axis,positive_layer_angle_deg=t1,negative_layer_angle_deg=t2)
            pb,pa=bbox(geom,c['rvec'],c['tvec'],scene.K)
            row.update(pred_bbox=pb,pred_area=pa,area_difference=pa-ga,area_ratio=pa/ga,relative_difference_percent=100*(pa/ga-1))
        records.append(row)
    with (out/'per_frame.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    valid=[r for r in records if r['pred_area'] is not None]
    rel=np.array([r['relative_difference_percent'] for r in valid]);absolute=np.array([r['area_difference'] for r in valid])
    assert len(records)==84 and len(valid)==81
    # Bin widths fixed by FD rule, without trimming extremes.
    bins_rel=np.histogram_bin_edges(rel,bins='fd');bins_abs=np.histogram_bin_edges(absolute,bins='fd')
    summary=dict(total=84,with_candidate=81,no_candidate=3,
        within_5_percent=int(sum(abs(rel)<=5)),within_10_percent=int(sum(abs(rel)<=10)),
        relative_difference_quantiles_percent={str(q):float(np.quantile(rel,q)) for q in [0,.25,.5,.75,1]},
        bin_edges_relative=bins_rel.tolist(),bin_edges_absolute=bins_abs.tolist(),
        bbox_definition='Axis-aligned envelope of all projected 54 facelet corner coordinates; same camera; full unrounded projection, no image clipping or ROI padding; width*height, no +1.',
        candidate_selection='Exactly the same saved candidates as the 84 failure example images. Missing candidates not treated as zero.',
        relative_definition='100 * (predicted_bbox_area / GT_bbox_area - 1)',absolute_definition='predicted_bbox_area - GT_bbox_area',binning='Freedman-Diaconis, all finite samples included')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with plt.rc_context({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42}):
        fig,axes=plt.subplots(1,3,figsize=(16,5.6),layout='constrained')
        for ax,values,bins,label,title in zip(axes,[rel,rel,absolute],[bins_rel,np.arange(-10,11,1),bins_abs],['100 ×（预测框面积 ÷ GT框面积 − 1）（%）','相对面积差（%）','预测框面积 − GT框面积（图像坐标平方单位）'],['相对面积差：全部81帧',f'局部放大：±10%内{sum(abs(rel)<=10)}帧，区间外{sum(abs(rel)>10)}帧','直接面积差：全部81帧']):
            counts,edges,_=ax.hist(values,bins=bins,color='#0072B2',edgecolor='white')
            for n,l,r in zip(counts,edges[:-1],edges[1:]):
                if n:ax.text((l+r)/2,n+.2,str(int(n)),ha='center',fontsize=8)
            ax.axvline(0,color='#D55E00',ls='--',label='面积相等')
            rug=values[(values>=bins[0])&(values<=bins[-1])]
            ax.plot(rug,np.full(len(rug),-.018),'|',color='#333333',alpha=.5,transform=ax.get_xaxis_transform(),clip_on=False)
            ax.set(xlabel=label,ylabel='帧数',title=title,ylim=(0,max(counts)*1.18));ax.legend(frameon=False)
            ax.spines[['top','right']].set_visible(False)
        axes[1].set_xlim(-10,10)
        fig.suptitle('失败帧：预测魔方bbox面积与GT面积的差异\n81帧有候选；另3帧无候选，未计入柱形',fontsize=15)
        fig.supxlabel('沿用失败示意图的候选；完整投影外接框，不取整、不加边、不裁到图像边界。\n正值：预测框偏大；负值：预测框偏小。面积相近仍可能有位置或内部面片偏差。',fontsize=10)
        fig.savefig(out/'bbox_area_histogram.png',dpi=200);fig.savefig(out/'bbox_area_histogram.pdf');plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if not k.startswith('bin_edges')},indent=2),flush=True)

if __name__=='__main__':main()
