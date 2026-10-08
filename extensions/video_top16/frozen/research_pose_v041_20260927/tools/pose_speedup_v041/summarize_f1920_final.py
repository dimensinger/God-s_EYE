import json
import numpy as np
from .common import WORK,read,write
from .full500 import BASE,DATA,OUT
from .run_distance_ab100 import jsonl

def main():
    truth=jsonl(DATA/'hidden_gt.jsonl');obs=jsonl(DATA/'observations.jsonl');lineage=jsonl(DATA/'error_lineage.jsonl')
    full={m:[read(OUT/m/f'{i:04d}.json') for i in range(500)] for m in ('C1','B')}
    for mode,rows in full.items():
        assert len(rows)==500 and [r['frame_index'] for r in rows]==list(range(500))
        assert all(r['frame_key']==truth[i]['frame_key'] for i,r in enumerate(rows))
        assert all(len(r['prediction']['candidates'])<=16 for r in rows)
    distances=np.array([np.linalg.norm(r['scene']['tvec_gt'])/3 for r in truth])
    sizes=np.array([min(r['scene']['cube_bbox'][2:]) for r in truth])
    groups={'5-10':np.flatnonzero(distances<10),'10-20':np.flatnonzero(distances>=10),
        'box_short_under220':np.flatnonzero(sizes<220),'box_short220-400':np.flatnonzero((sizes>=220)&(sizes<400)),
        'box_short_at_least400':np.flatnonzero(sizes>=400),
        'observations_at_most3':[i for i,r in enumerate(obs) if len(r['vertices_xy'])+len(r['centers_xy'])<=3],
        'missing':[i for i,r in enumerate(lineage) if any(r['kinds'][k]['missing_indices'] for k in ('center','vertex'))],
        'extra':[i for i,r in enumerate(lineage) if any(r['kinds'][k]['extras'] for k in ('center','vertex'))]}
    summary=read(OUT/'summary.json');timing=read(OUT/'serial_timing20.json')
    grouped={name:{'n':len(ids),**{m:sum(full[m][int(i)]['judgment']['top16'] for i in ids) for m in full}} for name,ids in groups.items()}
    pairs={}
    for mode in ('B','A_proj'):
        before={int(p.stem):read(p)['judgment']['top16'] for p in (BASE/'new_library'/mode).glob('*.json')}
        after={int(p.stem):read(p)['judgment']['top16'] for p in (BASE/'coarse_replay'/mode).glob('*.json')}
        pairs[mode]=dict(gained=[i for i in before if after[i] and not before[i]],lost=[i for i in before if before[i] and not after[i]])
    write(OUT/'final_analysis.json',dict(full=summary,groups=grouped,coarse_fixed100_pairs=pairs,
        timing=timing,all500_keys_verified=True,B_reused_fixed100=sum(r.get('reused_fixed100',False) for r in full['B'])))
    b=summary['B']['top16'];c=summary['C1']['top16'];bp=timing['results']['B']['p95_ms'];cp=timing['results']['C1']['p95_ms']
    passed=b>375
    text=f'''# 固定 1920 相机：执行结果

本轮固定 57 mm 魔方、5–20 个边长距离、1920 px 焦距。准确真值自检 **500/500** 通过，观测、真值、误差记录编号一致；无零关键点输入。新库 M0_d5_20 为 294912 条，朝向和层角与旧库相同，16 个距离档全部位于 5–20。旧库及旧配置保留。

## 固定 100 帧

| 方法 | 旧 5–40 库 | 新 5–20 库 | 新库加粗调整 |
|---|---:|---:|---:|
| A：三维参数最近 | 62 | 56 | 未跑 |
| A_proj：可见二维投影最近 | 未跑 | 80 | 83 |
| B：仅用观测选择 | 65 | 66 | 76 |

B 粗调整新增成功 10 帧，未丢失原成功帧。A_proj 新增成功 7 帧，同时丢失 4 帧。B 在框短边至少 400 px 的 20 帧中由 9 帧通过升到 14 帧。距离加密单独只使 B 净增 1 帧，粗调整才带来了较明显改善。

A_proj 按同类可见点的双向平均平方投影距离扫描全库，再选择 16 个起点。它只在离线选起点时使用真值；后续调整与 B 一样只使用观测。该诊断不能当作成功率上限。

## 完整 500 帧

| 方法 | Top-16 正确帧 | 通过率 | 串行 p95 |
|---|---:|---:|---:|
| C1 原配置 | {c}/500 | {c/5:.1f}% | {cp:.1f} ms |
| v0.4.1 新库 + 粗调整 | {b}/500 | {b/5:.1f}% | {bp:.1f} ms |

完整 500 帧包含参数完全一致的固定 100 帧结果，其余 400 帧新运行。所有编号完整且对应真值。耗时为预先抽定的同一 20 帧、预热后单进程顺序执行的初步 p95，包含候选检索和姿态调整，排除模型加载及离线真值判定。并行评估耗时未混入此表。测时输出还与完整评估中保存的候选逐项核对。

本轮完整 B {'达到' if passed else '尚未达到'}“超过 75%”的目标。{'可以据此设计下一阶段检索提速，但当前全库扫描仍需被替换。' if passed else '固定 100 帧的 76% 尚未在完整 500 帧站稳，暂不进入检索网络训练或提速改造。'}

按观测条件拆开，新方案在距离 5–10 个边长的 250 帧通过 {grouped['5-10']['B']} 帧，距离 10–20 的 250 帧通过 {grouped['10-20']['B']} 帧。外框短边至少 400 px 的 112 帧仅通过 {grouped['box_short_at_least400']['B']} 帧；观测点不超过 3 个的 25 帧仅通过 {grouped['observations_at_most3']['B']} 帧。包含漏点的 44 帧通过 {grouped['missing']['B']} 帧，包含多余点的 94 帧通过 {grouped['extra']['B']} 帧。这些分组会重叠，不能把各组失败数相加。大外框和极少观测点是下一轮最值得分别诊断的两类输入。

## 本轮实现及边界

粗阶段按观测 ROI 长边归一化，匹配范围 0.25 ROI、不匹配罚分对应 0.20 ROI、误差尺度 0.05 ROI。两轮、每轮最多 12 次优化步骤，只调整整体旋转和平移；随后执行原严格匹配和八参数调整。原最终外框面积差不超过 5%、最差可见面片覆盖至少 50%、近乎侧视面片的豁免规则均未放宽。

原严格匹配虽然写作 40 px，但相当于 20 px 的不匹配罚分会让更远点被放弃。本轮粗阶段使大框候选能够获得较宽的初始匹配范围。A_proj 和 B 仍有差距，说明候选选择仍有改进空间；A_proj 本身也存在失败及粗调整后退步的案例，不能把剩余问题全部归到检索。

没有改焦距、继续加密朝向库、训练检索模型或调整最终裁判。没有继续叠加局部朝向试探，因为第一项粗调整已使固定 100 帧达到进入全量验证的条件。本轮结果应作为下一次改动的固定对照，避免一轮内同时更改多个因素。

## 可复查资料

- `data_check/gt_self_check.json`、`data_check/input_integrity.json`：500 帧自检。
- `FROZEN_INPUT.json`、`library_check.json`：固定输入与候选库。
- `old_library/`、`new_library/`：旧/新库 A、B、A_proj 的逐帧候选和判定。
- `coarse_replay/`：相同起点的粗调整对照及逐帧诊断 CSV。
- `full500/B/`、`full500/C1/`：500 帧结果。
- `full500/final_analysis.json`：距离、框尺寸、点数、漏检和误检分组。
- `full500/serial_timing20.json`：串行测时的编号、逐帧数值和统计。

执行入口为 `tools/pose_speedup_v041/run_f1920_baselines.py`、`run_coarse100.py`、`run_f1920_full_suite.py`。实际求解配置为 `configs/pose_speedup_v041/f1920_coarse.json`，通过 `POSE_V041_CONFIG` 显式指定。1920 px 仍为本轮固定的模拟相机假设。
'''
    (BASE/'FINAL_REPORT.md').write_text(text,encoding='utf-8')
    write(WORK/'CURRENT_WORKING_SET.json',dict(dataset=str(DATA),library=str(LIBRARY_PATH()),config=str(WORK/'configs/pose_speedup_v041/f1920_coarse.json'),
        report=str(BASE/'FINAL_REPORT.md'),status='quality_reference_not_deployment_optimized',full500_B_hits=b))
    print('FINAL_REPORT',b,c,bp,cp,flush=True)

def LIBRARY_PATH():
    return WORK/'artifacts/pose_speedup_v041/20260927_run001/P2/M0_d5_20'
if __name__=='__main__':main()
