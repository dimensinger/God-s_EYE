"""All 19 saved PT failures in one sheet; no solver rerun or per-frame PNGs."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import io
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
from tools.pose_joint_error.plot_all_continuous_failures import make_figure,draw_observed
from tools.pose_joint_error.plot_visibility19_super import selection_key
from tools.pose_joint_error.reevaluate_four_conditions import coverage_score,bbox
from tools.pose_joint_error.run_p3_baseline import sub_observation
from tools.top64_uniform_error.generator_adapter import scene_from_gt
from tools.top64_uniform_error.recall_v2.iou_layer import render_prediction
from .common import RUN,TUNE,read,write,rows

OUT=RUN/'figures/PT_failed19'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[read(RUN/'B0/offline_oracle/PT'/f'{i:04d}.json') for i in range(64)]
    failed=[r for r in records if not r['judgment']['top16']]
    assert len(failed)==19 and sum(r['judgment']['top16'] for r in records)==45
    truth=rows(TUNE/'hidden_gt.jsonl',64);observations=rows(TUNE/'observations.jsonl',64)
    metric_path=OUT/'diagnostic_metrics.json'
    if metric_path.exists(): measured=read(metric_path)
    else:
        measured=[]
        for record in failed:
            i=record['frame_index'];scene=scene_from_gt(truth[i]['scene'])
            assert record['frame_key']==truth[i]['frame_key']==observations[i]['frame_key']
            ids=[j for j in scene.gt_render.visible_physical_ids if scene.gt_render.regions_by_physical_id[j].view_angle_deg<80.-1e-10]
            stored={c['candidate_id']:c for c in record['judgment']['candidate_judgments']}
            _,gt_area=bbox(scene.gt_geometry,scene.rvec_gt,scene.tvec_gt,scene.K)
            candidates=[]
            for candidate in record['prediction']['candidates']:
                geom,render=render_prediction(scene,candidate,scale=1)
                assert render.status.value=='OK'
                cov=coverage_score(scene.gt_render,render,ids)
                old=stored[candidate['candidate_id']]
                _,area=bbox(geom,candidate['rvec'],candidate['tvec'],scene.K)
                assert abs(area/gt_area-1-old['bbox_relative_difference'])<1e-9
                if 'min_coverage' in old:assert abs(cov['min_coverage']-old['min_coverage'])<1e-8
                assert not(old['bbox_pass'] and cov['coverage_pass'])
                candidates.append(dict(old,**cov))
            measured.append(dict(frame_index=i,frame_key=record['frame_key'],candidate_count=len(candidates),candidates=candidates))
            print('MEASURED',i,flush=True)
        write(metric_path,measured)
    assert [r['frame_index'] for r in measured]==[r['frame_index'] for r in failed]
    with mpl.rc_context({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'figure.facecolor':'white','savefig.facecolor':'white'}):
        width,height,header=2400,732,280
        sheet=Image.new('RGB',(4800,10*height+header),'white');draw=ImageDraw.Draw(sheet)
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',30);heading=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',46)
        captions=[('PT正式对照：64帧中通过45帧，以下为全部19个失败帧',heading),
            ('PT：预测点对应 + 真值层角；原始观测误差保留。无候选帧也保留。只补绘图诊断，不重新求解。',font),
            ('判据：框面积相对差绝对值 ≤5%；最差面片覆盖 ≥50%。覆盖 = 连续投影相交面积 / GT面积，近侧视 ≥80° 免检。',font),
            ('展示候选：满足条件最多 → 超限最小 → 原排名；使用GT，仅供诊断。每帧前三图同坐标、同尺度，各帧独立缩放。',font),
            ('蓝色实线：GT；橙色虚线：预测；绿色空心圆：观测中心；紫色空心三角：观测顶点；GT上的 + / × 为可见真值点。',font)]
        y=12
        for text,font_ in captions:draw.text((30,y),text,font=font_,fill='#111111');y+=64 if font_==heading else 48
        manifest=[]
        for n,(record,row) in enumerate(zip(failed,measured)):
            i=row['frame_index'];obs=sub_observation(observations[i],observations[i]['observed_rois'][0])
            selected=max(row['candidates'],key=selection_key) if row['candidates'] else None
            display=dict(row,candidates=[]);worst=None
            if selected:
                pairs=[dict(p,iou=p['coverage']) for p in selected['pairs']]
                worst=min(pairs,key=lambda p:p['coverage'])
                display['candidates']=[dict(selected,min_iou=selected['min_coverage'],pairs=pairs)]
            fig,_=make_figure(display,truth[i],obs,record['prediction'],highlight_pair=worst)
            axes=fig.axes
            # Do not mark all projected points as visible: only draw actual observations here.
            for collection in list(axes[1].collections):collection.remove()
            draw_observed(axes[1],obs)
            count=len(obs['centers_xy'])+len(obs['vertices_xy'])
            axes[0].set_title('GT（真实状态）',fontsize=12)
            axes[1].set_title('预测 + 实际观测点',fontsize=12)
            axes[2].set_title('GT 与预测叠加',fontsize=12)
            if selected:
                status=lambda k:'通过' if selected[k] else '未通过'
                fig.suptitle(f"PT 帧 {i:04d} | 展示候选排名 {selected['rank']} / {row['candidate_count']}\n"
                    f"框面积差 {selected['bbox_relative_difference']*100:+.2f}%：{status('bbox_pass')}    "
                    f"最差覆盖 {selected['min_coverage']*100:.2f}%：{status('coverage_pass')}",fontsize=14,fontweight='bold')
                axes[3].set_title(f"最差面片放大\n覆盖 {worst['coverage']*100:.2f}%（要求 ≥50%）",fontsize=12)
                axes[2].set_xlabel(f"观测 {count} 点；最差面片GT面积 {worst['gt_area']:.2f} px²，相交面积 {worst['intersection_area']:.2f} px²\n"
                    f"GT面片侧视角 {worst['gt_angle_deg']:.2f}°；放大图单独缩放",fontsize=9,labelpad=5)
            else:
                fig.suptitle(f'PT 帧 {i:04d} | 无候选 | 实际观测 {count} 点',fontsize=16,fontweight='bold')
                for text in list(axes[1].texts):text.remove()
                for text in list(axes[3].texts):text.remove()
                axes[1].set_title('仅显示实际观测点：未输出候选',fontsize=12)
                axes[2].set_title('无预测可叠加',fontsize=12)
                axes[3].set_title('无面片可比较',fontsize=12)
                axes[3].text(.5,.5,'无候选，覆盖比例不适用',transform=axes[3].transAxes,ha='center',fontsize=12)
                axes[2].set_xlabel(f"程序返回：{record['proposal_details']['status']}；无候选不记为0%覆盖",fontsize=9)
            for legend in list(fig.legends):legend.remove()
            buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=120);plt.close(fig);buffer.seek(0)
            with Image.open(buffer) as tile:
                assert tile.size==(width,height)
                sheet.paste(tile.convert('RGB'),((n%2)*width,(n//2)*height+header))
            buffer.close()
            manifest.append(dict(frame_index=i,frame_key=row['frame_key'],candidate_count=row['candidate_count'],
                candidate_id=selected['candidate_id'] if selected else None,rank=selected['rank'] if selected else None,
                minimum_coverage=selected['min_coverage'] if selected else None,
                bbox_relative_difference=selected['bbox_relative_difference'] if selected else None,row=n//2+1,column=n%2+1))
            print('DRAWN',i,flush=True)
        draw=ImageDraw.Draw(sheet)
        for n in range(10):draw.line((0,header+n*height,4800,header+n*height),fill='#888888',width=3)
        draw.line((2400,header,2400,sheet.height),fill='#888888',width=3)
        draw.text((2440,header+9*height+60),'全部19帧已列出；其中2帧无候选。本格留空。',font=font,fill='#444444')
        path=OUT/'PT_all_19_failures_super.png';sheet.save(path,dpi=(120,120))
        write(OUT/'manifest.json',dict(frames=manifest,size=list(sheet.size),source=str(RUN/'B0/offline_oracle/PT'),
            observation_source=str(TUNE/'observations.jsonl'),truth_source=str(TUNE/'hidden_gt.jsonl'),
            solver_rerun=False,individual_frame_images_saved=False,coverage='continuous intersection / GT area; not raster IoU',
            candidate_selection='two conditions passed count, then normalized excess, then original rank; GT used offline only'))
        (OUT/'README.md').write_text('19个PT失败帧的四栏诊断合成图：GT、预测与观测点、叠加、最差覆盖面片。'
            '17帧有候选，2帧无候选。颜色并用实线/虚线及圆/三角标记。前三栏每帧共用坐标，最差面片放大另用坐标。'
            '只用保存的候选，补算连续投影面积以选诊断图；没有重新求解、改变输入或通过率。'
            '旧绘图函数的IoU标题均替换为覆盖比例；无候选覆盖不适用。每帧所选候选、数值及来源见manifest.json。\n',encoding='utf-8')
        with Image.open(path) as check:assert check.mode=='RGB' and check.size==(4800,7600);check.verify()
        print(str(path),flush=True)

if __name__=='__main__':main()
