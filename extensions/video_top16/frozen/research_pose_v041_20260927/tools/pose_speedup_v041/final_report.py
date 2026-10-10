"""Readable report after both frozen 500-frame experiments finish."""
from .common import RUN,WORK,read,status

def main():
    result=read(RUN/'P5/summary.json');a=result['full500']['A'];b=result['full500']['B']
    ai=result['inside_domain']['A'];bi=result['inside_domain']['B'];pair=result['paired_top16']
    lines=[
        '# v0.4.1 标准500帧重新评估',
        '',
        '已复用原标准500帧中的观测、GT和误差来源。候选中心固定为输入ROI正中心，完整库为36组层角×512朝向×16个距离档；距离范围严格为5–40个魔方边长。旧C1和生产入口未改。',
        '',
        f"这批GT里{result['domain']['below5']}帧小于5个边长，只有{result['domain']['inside']}帧落在5–40范围内。因此全500的数字主要检验范围外输入，范围内结果只有17个例子，估计很不稳定。全部500帧保留在主分母，没有按GT删帧。",
        '',
        '| 集合 | A：借助GT挑16个初始候选 | B：只看观测挑16个初始候选 |',
        '|---|---:|---:|',
        f"| 全500帧 Top16 | {a['top16']}/500 | {b['top16']}/500 |",
        f"| 距离5–40的{ai['frames']}帧 Top16 | {ai['top16']}/{ai['frames']} | {bi['top16']}/{bi['frames']} |",
        f"| 范围外{result['outside_domain']['A']['frames']}帧 Top16 | {result['outside_domain']['A']['top16']}/{result['outside_domain']['A']['frames']} | {result['outside_domain']['B']['top16']}/{result['outside_domain']['B']['frames']} |",
        '',
        f"两者都通过{pair['both']}帧，仅A通过{pair['A_only']}帧，仅B通过{pair['B_only']}帧，两者均未通过{pair['neither']}帧。",
        '',
        'A只在选择初始库状态时使用GT，随后仍使用原观测微调、排序并以同一裁判判分；它是有限候选恢复检查，不能称理论上限。B选择器的输入只有观测和只读库，不读取GT、误差来源或A结果。',
        '',
        f"A/B空输出分别为{a['empty']}/{b['empty']}帧；无观测{a['no_observations']}/{b['no_observations']}帧。全量分类、各误差组、起点数量和并行诊断耗时记录在P5/summary.json。",
        '',
        '真值姿态与自身在原裁判上比较500/500通过。A在范围内失败的4帧是0048、0071、0392、0424：都有16个输出；部分候选框面积接近，但可见面片覆盖仍不足。',
        '',
        '候选库生成耗时及内存记录见P2/checks.json。实验保存的逐帧时间包含候选检索、微调和输出检查，排除离线GT判分与文件写入；运行时有4个进程并行，因此它只用于定位耗时，不能与旧C1的历史毫秒数字直接相比。',
        '',
        '这500帧已经用于以往开发比较，不是新的独立测试集。C1历史目录里带有“baseline”的名称不足以确认权重和同一配置，本轮没有填入未经核实的C1结果。旧v0.4的128×4全域压力数据具有不同距离与人为ROI扰动，不与本次做逐点百分点差值。',
        '',
        '原输入来自 G:/GodsEye_bk/legacy/original_tree/handoff_20260910/rubiks-cube-perception/artifacts/pose_joint_error_v2/20260923_real3059_joint500，三个原始逐帧文件复制到新工作区inputs/standard500。生成器未运行，原文件未移动。',
        ''
    ]
    if ai['frames']<30:
        lines.append('下一步最需要解决的是评估集与5–40工作距离不匹配：要判断该距离范围的可靠恢复率，需要足够多的范围内几何，同时保留既有真实误差联合模式。此结论不由本轮17个例子推断成稳定成功率。')
    (RUN/'FINAL_REPORT_v0.4.1.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (WORK/'README.md').write_text('# v0.4.1 独立工作区\n\n原仓库提供虚拟环境和几何/裁判依赖；标准500帧原始输入复制在inputs/standard500。\n\n从本目录启动：\n\n```powershell\n$env:PYTHONPATH="D:/Projects/other/GodsEye/handoff_20260910/rubiks-cube-perception"\n& "D:/Projects/other/GodsEye/handoff_20260910/rubiks-cube-perception/.venv/Scripts/python.exe" -m tools.pose_speedup_v041.experiments A\n& "D:/Projects/other/GodsEye/handoff_20260910/rubiks-cube-perception/.venv/Scripts/python.exe" -m tools.pose_speedup_v041.experiments B\n& "D:/Projects/other/GodsEye/handoff_20260910/rubiks-cube-perception/.venv/Scripts/python.exe" -m tools.pose_speedup_v041.summarize\n```\n\n完整结论：artifacts/pose_speedup_v041/20260927_run001/FINAL_REPORT_v0.4.1.md。\n',encoding='utf-8')
    status('P5','COMPLETE',report=str(RUN/'FINAL_REPORT_v0.4.1.md'),A_full=a['top16'],B_full=b['top16'],A_domain=ai['top16'],B_domain=bi['top16'],domain_frames=ai['frames'])
    print('FINAL_REPORT_COMPLETE',flush=True)
if __name__=='__main__':main()
