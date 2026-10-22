"""只汇总九次已完成的严格验收运行；不会把筛选样本混入最终统计。"""
import argparse,json,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
r=json.loads(a.benchmark.read_text());runs=r['runs'];assert len(runs)==9 and all(x['correct'] for x in runs)
groups={}
for x in runs:groups.setdefault((x['execution'],x['conversion']),[]).append(x)
assert len(groups)==3 and all(len(x)==3 for x in groups.values())
base=statistics.median(x['wall_seconds'] for x in groups['serial','reference'])
lines=['# yyf7.5 严格等价加速：最终实测','','全部九次运行通过冻结基准比较：527帧、225个相同接纳帧、83个相同原始动作、54/54重放；BGR、掩膜、颜色和离散姿态选择一致，姿态浮点使用固定rtol=1e-7、atol=1e-9。', '',f"运行代码提交：`{r['git_commit']}`。流水统一4线程、4槽；默认入口仍为serial/reference，未合并main。",'', '## 端到端结果','', '| 模式 | 三次完整耗时（秒） | 中位数（秒） | 相对串行 | 输入FPS | RSS峰值范围（GiB） |','|---|---|---:|---:|---:|---|']
summary=[]
for key in [('serial','reference'),('pipeline','reference'),('pipeline','lut')]:
    xs=groups[key];times=[x['wall_seconds'] for x in xs];med=statistics.median(times);memory=[x['peak_aggregate_rss']/2**30 for x in xs]
    row=dict(mode='/'.join(key),wall_samples=times,median_wall=med,speedup=base/med,input_fps=527/med)
    summary.append(row)
    lines.append(f"| {row['mode']} | {', '.join(f'{t:.2f}' for t in times)} | {med:.2f} | {base/med:.2f}× | {527/med:.2f} | {min(memory):.2f}–{max(memory):.2f} |")
lines+=['','计时从命令启动到结果及摘要写入、进程退出；每次新进程和新构建/缓存目录，包含资源检查、编译、加载、处理与搜索。顺序按三轮轮换，OS文件缓存未清空；RSS为进程树采样合计，共享页可能重复计数。','', '最后一次串行和流水原版分别为490.98、319.51秒，同时记录到较高系统负载；保留全部样本，未剔除慢值。三个重复样本不足以给出可靠的置信区间。', '', '线程数是请求的计算预算，不是整个进程的线程总数；Mac OpenCV实际可能报告12线程，原始记录保留每个运行的实际线程池和解码器线程数。', '', '## 阶段分析','', '| 模式 | 加载中位数 | 流水/推理墙钟中位数 | 读取累计中位数 | 检测+姿态累计中位数 | 分割累计中位数 | 搜索中位数 |','|---|---:|---:|---:|---:|---:|---:|']
for key,xs in groups.items():
    def med(f):return statistics.median(f(x['timing']) for x in xs)
    vals=[med(lambda t:t['loading_seconds']),med(lambda t:t['video_inference_wall_seconds']),med(lambda t:t['stages']['decode']['total_seconds']),med(lambda t:t['stages']['detector']['total_seconds']+t['stages']['pose']['total_seconds']),med(lambda t:t['stages']['segmenter']['total_seconds']),med(lambda t:t['search_seconds'])]
    lines.append('| '+'/'.join(key)+' | '+' | '.join(f'{v:.2f}' for v in vals)+' |')
lines+=['','表中单位秒。并发阶段累计时间发生重叠，不能相加当作墙钟。读取仍包含解码、HLG转换、画面定向；LUT仅优化逆曲线，不代表整个转换已优化。','', '读取仍是主要瓶颈：组合方案读取累计约167秒，接近173秒的推理墙钟。与此同时检测＋姿态累计从流水原版约85秒升至约109秒，提示并发资源争用；不能假定各阶段独立耗时保持不变。下一步读取提速后，检测/姿态与分割会逐渐限制吞吐。', '', '## 正确性、配置和复现','', '- 六组线程/队列配置均完整通过；筛选耗时282.80–290.42秒，差异小。按单次最快规则选4线程/4槽，随后独立运行本报告的九个样本，不主张线程4显著优于1或2。','- 原版/LUT全527帧逐像素对比通过，且匹配黄金BGR哈希；69项回归测试通过。','- 冻结基准提交9a47b29；有界流水提交fe7fe25；LUT及最终运行代码提交eaa240f。完整基准清单位于`test/latest_integration/yyf_frozen`，本地大文件归档位于`data/baselines/yyf7_5_20261022`。','- 运行仍限于已验证的这段练习视频；不能据此宣称多场景准确性或近实时能力。','', '```bash','.venv-latest-mac-main/bin/python scripts/benchmark_acceleration.py \\','  --mode bench --threads 4 --capacity 4 --output output/new_acceleration_benchmark','.venv-latest-mac-main/bin/python scripts/yyf_acceptance.py compare RUN_DIR','```','', '生产调用通过`run.py`原有视频/资源/打乱参数，额外指定`--execution pipeline --queue-capacity 4 --threads 4 --color-conversion lut`。验收仍使用原始打乱，参考解法只供事后检查。','', '详见[实施记录](IMPLEMENTATION.md)、[线程/队列筛选](grid_results.json)、[完整像素验证](hlg_pixel_verification.json)和[完整benchmark原始记录](final_benchmark.json)。']
fast=statistics.median(x['wall_seconds'] for x in groups['pipeline','lut'])
reference=statistics.median(x['wall_seconds'] for x in groups['pipeline','reference'])
lines+=['', '## 推荐与下一步', '', f'组合方案相对串行耗时减少{(1-fast/base)*100:.1f}%；LUT在流水基础上额外减少{(1-fast/reference)*100:.1f}%。', '', '推荐将pipeline/lut、4线程、4槽作为当前yyf7.5离线任务的显式运行配置。暂不提升为所有输入的全局默认，也不合并main：目前严格验收仅覆盖这一段视频。下一步应扩充视频验收，再评估剩余HLG矩阵/输出曲线和分割耗时；本轮不引入近似转换、抽帧或更深搜索。']
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text('\n'.join(lines)+'\n')
(a.output.parent/'final_benchmark.json').write_text(json.dumps(r,indent=2)+'\n')
(a.output.parent/'final_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
