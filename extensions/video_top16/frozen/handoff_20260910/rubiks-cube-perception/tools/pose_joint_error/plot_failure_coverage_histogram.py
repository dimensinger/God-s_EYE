"""GT-area coverage distribution for the fixed 84 illustrated failed frames."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core.metrics.facelet_geometry import polygon_regions_iou
from tools.pose_joint_error.reevaluate_continuous_iou import RUN, read_jsonl
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction

def main():
    out=RUN/'figures/failure_coverage_histogram';out.mkdir(exist_ok=True)
    illustrated=json.loads((RUN/'figures/continuous_top16_failures_v1/manifest.json').read_text(encoding='utf-8'))
    judges={r['frame_key']:r for r in read_jsonl(RUN/'p6/judge_continuous_iou_all16_v2/rows.jsonl')}
    gt={r['frame_key']:r for r in read_jsonl(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')}
    predictions={r['frame_key']:r for r in read_jsonl(RUN/'p6/solve_B0/predictions.jsonl')}
    rows=[];details=[]
    for index,item in enumerate(illustrated):
        key=item['frame_key'];cid=item['best_candidate_id']
        row=dict(frame_key=key,candidate_id=cid,rank=item['best_candidate_rank'],minimum_gt_coverage=None,coverage_of_lowest_iou_pair=None,minimum_iou=item['minimum_iou'],worst_coverage_gt_id=None)
        if cid is not None:
            scene=scene_from_gt(gt[key]['scene'])
            c=next(c for c in predictions[key]['candidates'] if c['candidate_id']==cid)
            saved=next(c for c in judges[key]['candidates'] if c['candidate_id']==cid)
            _,rendered=render_prediction(scene,c)
            pairs=[]
            for pair in saved['pairs']:
                g=scene.gt_render.regions_by_physical_id[pair['gt_id']]
                intersection=0.
                if pair['pred_id'] is not None:
                    p=rendered.regions_by_physical_id[pair['pred_id']]
                    measurement=polygon_regions_iou(g,p)
                    assert measurement.iou is not None
                    assert abs(measurement.iou-pair['iou'])<1e-7
                    intersection=measurement.intersection_area_px2
                coverage=intersection/g.area_px2
                assert -1e-8<=coverage<=1+1e-8
                pairs.append(dict(**pair,gt_area=g.area_px2,intersection=intersection,gt_coverage=coverage,gt_angle=g.view_angle_deg))
            worst=min(pairs,key=lambda p:p['gt_coverage'])
            row.update(minimum_gt_coverage=worst['gt_coverage'],worst_coverage_gt_id=worst['gt_id'],coverage_of_lowest_iou_pair=min(pairs,key=lambda p:p['iou'])['gt_coverage'])
            details.append(dict(frame_key=key,candidate_id=cid,pairs=pairs))
        rows.append(row)
        if (index+1)%16==0: print('Completed',index+1,flush=True)
    values=np.array([r['minimum_gt_coverage']*100 for r in rows if r['minimum_gt_coverage'] is not None])
    assert len(rows)==84 and len(values)==81
    with (out/'per_frame.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'per_facelet.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    summary=dict(total_failures=84,frames_with_candidate=81,no_candidate=3,
        below_25=int(sum(values<25)),from_25_to_50=int(sum((values>=25)&(values<50))),from_50_to_75=int(sum((values>=50)&(values<=75))),above_75=int(sum(values>75)),
        quantiles_percent={str(q):float(np.quantile(values,q)) for q in [0,.25,.5,.75,1]},
        bins_5_percent=np.histogram(values,bins=np.arange(0,101,5))[0].tolist(),bins_10_percent=np.histogram(values,bins=np.arange(0,101,10))[0].tolist(),
        definition='Minimum intersection / GT area across retained GT facelets, using fixed candidate and one-to-one pairing from the 84 example figures; no new candidate selection or pairing.',
        missing='3 frames without candidates excluded from numeric histograms, retained as missing in per_frame.csv',
        source='p6/judge_continuous_iou_all16_v2/rows.jsonl',smoothing='none')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with plt.rc_context({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'pdf.fonttype':42}):
        fig,axes=plt.subplots(1,2,figsize=(13,5.6),layout='constrained',sharey=True)
        for ax,step in zip(axes,[5,10]):
            counts,edges,_=ax.hist(values,bins=np.arange(0,101,step),color='#0072B2',edgecolor='white',linewidth=1)
            for n,left,right in zip(counts,edges[:-1],edges[1:]):
                if n: ax.text((left+right)/2,n+.3,str(int(n)),ha='center',fontsize=9)
            ax.axvline(75,color='#D55E00',ls='--',lw=1.5,label='75%参考线')
            ax.plot(values,np.full(len(values),-.018), '|',color='#333333',alpha=.6,transform=ax.get_xaxis_transform(),clip_on=False)
            ax.set(xlim=(0,100),ylim=(0,max(summary['bins_10_percent'])*1.2),xlabel='每帧最差GT面积覆盖比例（%）',title=f'每组跨度 {step} 个百分点')
            ax.set_xticks(np.arange(0,101,10));ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
        axes[0].set_ylabel('帧数')
        fig.suptitle('失败帧中，最差面片的GT面积覆盖比例\n81帧有候选；另3帧无候选，未计入柱形',fontsize=15)
        fig.supxlabel('覆盖比例 = 连续投影重叠面积 ÷ GT面积；沿用示意图候选与配对。下方短线表示逐帧原始值。\n两种分组跨度用于检查形状是否稳定；覆盖比例与原验收IoU不同。',fontsize=10)
        fig.savefig(out/'coverage_histogram.png',dpi=200)
        fig.savefig(out/'coverage_histogram.pdf')
        plt.close(fig)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
