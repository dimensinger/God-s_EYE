"""One contact sheet of the final 47 failures; no per-frame image files."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import matplotlib as mpl
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from tools.pose_joint_error.plot_all_continuous_failures import (
    RUN, read_jsonl, make_figure, scene_from_gt, render_prediction,
)
from tools.pose_joint_error.reevaluate_four_conditions import coverage_score

SOURCE = RUN / 'p6/middle_refined_full512_v1'
OUT = RUN / 'figures/final47_four_condition_failures_v1'
FIELDS = ['layer_pass', 'angle_pass', 'bbox_pass', 'coverage_pass']


def measure(task):
    row, gt, prediction = task
    if not row['candidates']:
        return row
    scene = scene_from_gt(gt['scene'])
    by_id = {c['candidate_id']: c for c in prediction['candidates']}
    for c in row['candidates']:
        if not c.get('valid'):
            continue
        _, rendered = render_prediction(scene, by_id[c['candidate_id']], scale=1)
        if rendered.status.value != 'OK':
            raise ValueError('Invalid candidate render')
        score = coverage_score(scene.gt_render, rendered, row['eval_ids'])
        if c.get('coverage_pass') is not None:
            assert c['coverage_pass'] == score['coverage_pass']
            assert abs(c['min_coverage'] - score['min_coverage']) < 1e-8
        c.update(score)
        assert not all(c.get(f) for f in FIELDS), 'Previously failed frame now passes'
    return row


def selection_key(c):
    count = sum(bool(c.get(f)) for f in FIELDS)
    penalty = (max(0, c.get('max_angle_error_deg', 1e6)/10 - 1)
               + max(0, abs(c.get('bbox_relative_difference', 1e6))/.05 - 1)
               + max(0, (.5 - (c.get('min_coverage') or 0))/.5))
    return count, -penalty, -c['rank']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = sorted((r for r in read_jsonl(SOURCE/'judge_rows.jsonl') if not r['top16_hit']),
                  key=lambda r:r['frame_key'])
    assert len(rows) == 47 and len({r['frame_key'] for r in rows}) == 47
    def index(path):
        return {r['frame_key']:r for r in read_jsonl(path)}
    gt = index(RUN/'p2/confirmation/J_empirical_v1/hidden_gt.jsonl')
    obs = index(RUN/'p2/confirmation/J_empirical_v1/observations.jsonl')
    pred = index(SOURCE/'predictions.jsonl')
    if '--reuse-measurements' in sys.argv:
        measured=json.loads((OUT/'diagnostic_metrics.json').read_text(encoding='utf-8'))
        assert [r['frame_key'] for r in measured] == [r['frame_key'] for r in rows]
    else:
      with ProcessPoolExecutor(max_workers=6) as pool:
        measured = []
        for r in pool.map(measure, [(r,gt[r['frame_key']],pred[r['frame_key']]) for r in rows]):
            measured.append(r)
            print(f"Measured {len(measured)}/47", flush=True)
    (OUT/'diagnostic_metrics.json').write_text(json.dumps(measured,ensure_ascii=False,indent=2),encoding='utf-8')
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                         'axes.unicode_minus':False, 'figure.facecolor':'white','savefig.facecolor':'white'})
    tile_w, tile_h, header = 2400, 732, 220
    sheet = Image.new('RGB',(tile_w*2,tile_h*24+header),'white')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',30)
    heading = ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',48)
    draw.text((35,15),'最新完整重跑：47 个未通过帧 / 512 帧',font=heading,fill='#111111')
    draw.text((35,85),'标准：转动层一致；角度差 ≤10°；框面积相对差 ≤5%；最差面片覆盖 ≥50%。覆盖 = 连续投影相交面积 / GT面片面积。',font=font,fill='#222222')
    draw.text((35,132),'每帧展示满足条件最多的候选，同分时取超限程度较小者，再按原排名。此选择使用GT，仅用于诊断；不改变原候选排序。',font=font,fill='#222222')
    draw.text((35,176),'蓝色实线：GT；橙色虚线：预测；绿色空心圆：观测中心；紫色空心三角：观测顶点。近侧视 ≥80° 的GT面片免检。',font=font,fill='#222222')
    manifest=[]
    for i,row in enumerate(measured):
        key=row['frame_key']; number=key.split(':')[1]
        valid=[c for c in row['candidates'] if c.get('valid')]
        selected=max(valid,key=selection_key) if valid else None
        worst=None
        display=dict(row,candidates=[])
        if selected is not None:
            # The old drawing helper only uses iou for its temporary titles and
            # pair selection. Replace ALL such titles below with GT coverage.
            pairs=[dict(p,iou=p['coverage']) for p in selected['pairs']]
            worst=min(pairs,key=lambda p:p['coverage'])
            display['candidates']=[dict(selected,min_iou=selected['min_coverage'],pairs=pairs)]
        fig,_=make_figure(display,gt[key],obs[key],pred[key],highlight_pair=worst)
        a=fig.axes
        a[0].set_title('GT（真实状态）',fontsize=12)
        if selected is None:
            fig.suptitle(f'帧 {number} | 未输出任何候选',fontsize=16,fontweight='bold',color='#A03020')
            a[1].set_title('预测：无候选',fontsize=12)
            a[2].set_title('无预测可叠加',fontsize=12)
            a[3].set_title('无面片可比较',fontsize=12)
            a[2].set_xlabel(f"观测点数 {len(obs[key].get('centers_xy',[]))+len(obs[key].get('vertices_xy',[]))}",fontsize=10)
        else:
            ok=lambda name:'通过' if selected[name] else '未通过'
            title=(f"帧 {number} | 候选排名 {selected['rank']} / {row['candidate_count']}\n"
                   f"转动层：{ok('layer_pass')}   角度差 {selected['max_angle_error_deg']:.2f}°：{ok('angle_pass')}   "
                   f"框面积差 {selected['bbox_relative_difference']*100:+.2f}%：{ok('bbox_pass')}   "
                   f"最差覆盖 {selected['min_coverage']*100:.2f}%：{ok('coverage_pass')}")
            fig.suptitle(title,fontsize=13,fontweight='bold')
            a[1].set_title('预测 + 观测点',fontsize=12)
            a[2].set_title('GT与预测叠加',fontsize=12)
            a[3].set_title(f"最差面片放大\n覆盖 {worst['coverage']*100:.2f}%（要求 ≥50%）",fontsize=12)
            angles=lambda values:', '.join(f'{v:.2f}°' for v in values)
            a[2].set_xlabel(f"统一坐标后：GT {selected['gt_axis']} ({angles(selected['gt_angles_deg'])})；预测 {selected['mapped_pred_axis']} ({angles(selected['aligned_pred_angles_deg'])})；"
                           f"最差面片GT面积 {worst['gt_area']:.3f}，相交面积 {worst['intersection_area']:.3f}，侧视角 {worst['gt_angle_deg']:.2f}°",fontsize=7.5,labelpad=4)
        # Shared legend is in the sheet header; reserve the bottom for numbers.
        for legend in list(fig.legends):
            legend.remove()
        buffer=io.BytesIO()
        fig.savefig(buffer,format='png',dpi=120)
        plt.close(fig)
        buffer.seek(0)
        with Image.open(buffer) as tile:
            assert tile.size==(tile_w,tile_h),tile.size
            sheet.paste(tile.convert('RGB'),((i%2)*tile_w,(i//2)*tile_h+header))
        buffer.close()
        manifest.append(dict(frame_key=key,candidate_id=None if selected is None else selected['candidate_id'],
                             rank=None if selected is None else selected['rank'],row=i//2+1,column=i%2+1))
        print(f"Drawn {i+1}/47: {number}",flush=True)
    draw=ImageDraw.Draw(sheet)
    for y in range(24):draw.line((0,header+y*tile_h,4800,header+y*tile_h),fill='#888888',width=3)
    draw.line((2400,header,2400,sheet.height),fill='#888888',width=3)
    draw.text((2440,header+23*tile_h+60),'以上已包含全部47帧；此格留空。',font=font,fill='#555555')
    path=OUT/'all_47_failures_super.png'
    sheet.save(path,dpi=(120,120))
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'README.md').write_text('本图展示 middle_refined_full512_v1 的全部47个未通过帧。每帧四图分别为GT、预测与观测点、叠加、最差覆盖面片。\n\n'
        '展示候选选择：先取满足四项条件数量最多者，再取角度、框面积、覆盖的归一化超限量之和最小者，最后按原排名。只用于诊断。所有面积均来自连续多边形，绘图分辨率不参与计算。保留3个无候选帧。未保留逐帧图像。\n',encoding='utf-8')
    with Image.open(path) as check:
        check.verify()
    assert len(manifest)==47 and sum(m['candidate_id'] is None for m in manifest)==3
    print(json.dumps(dict(path=str(path),size=sheet.size,frames=len(manifest)),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
