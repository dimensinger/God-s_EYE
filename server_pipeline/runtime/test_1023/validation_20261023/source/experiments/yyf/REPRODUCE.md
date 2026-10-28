# yyf7.5 视频复原：复现与验收

## 结论

此单视频验收通过。由真实自动视频观测评分选出的第 1 名动作，从已授权人工打乱初态回放后，54 格全部复原。两组有限对照均通过；仓库 CLI 的一次确定性复跑中，全部 512 个候选状态、路径、分数和逐帧 trace 完全一致。未验证其他视频泛化或逐动作精确时间标定。

搜索只读取自动缓存、C3/C6表和人工初态。没有人工复盘动作、终态奖励、初态求解器、末尾补解或在候选中挑选已复原者。独立验收发生在搜索输出之后。

## 命令（在仓库根目录）

原始输入和模型来自用户 yyf_runtime_assets.tar.gz，按 doc/cloud_run_handoff.md 放置。使用独立 Python 环境，主环境与姿态环境不能混用。

```bash
# 只生成观测（约403秒，CPU；保留原版默认K）
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 \
  <main-python> run.py test_Vedio/yyf7.5.MOV \
  --color-mode cnn --device cpu --pose-python <pose-python> \
  --scramble "U L D F U' L2 U L' B' D2 R' D L2 U2 R2 L2 D B2 U D'" \
  --s0-frame 0 --output-dir output/yyf_auto \
  --diagnostics --no-review --skip-beam-search --skip-visualize

# 视频缓存推断；输出目录必须不存在（约20秒，CPU）
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 \
  <main-python> scripts/search_video_observations.py \
  --pkl-dir output/yyf_auto --table-dir models/bfs_tables \
  --scramble "U L D F U' L2 U L' B' D2 R' D L2 U2 R2 L2 D B2 U D'" \
  --s0-frame 0 --output output/yyf_noise \
  --beam-width 512 --max-depth 3 --steps-per-move 5 \
  --action-cost 1 --outlier-budget 2 --fps 60

# 回归测试
<main-python> -m unittest discover -s test/temporal -p 'test_*.py'
```

<main-python>/<pose-python> 必须替换成实际解释器路径；Windows用相应venv Scripts/python.exe，线程变量需用PowerShell语法设置。Linux验证环境的完整pip freeze随实验包保存。CLI默认仍为保守小束宽，复现成功配置务必显式使用以上参数。严格搜索入口保持不变。

CLI输出 result.json（全部候选）、rank0_moves.txt（自动评分首选）、frames.jsonl、summary.log、run_metadata.json（输入、源码及六表SHA256）。不得将 result.solved=None 理解为失败；搜索不负责终态验收。外部独立验证器读取输出检查终态。

## 修复

1. 按已检测中心唯一确定合法立方体旋转，变换全部54格与同一可见性掩码。旧逻辑只换整面，不旋转面内格子。
2. 修复深搜索红/橙回退的未定义数组变量。
3. 新增可选显式错色代价+动作代价的有界时序束搜索，使用现存C3/C6表，逐段验证基本动作与表置换一致。
4. 表中M/E/S是内部复合动作；输出展开成已验证基本面转动，拒绝未定义的M'，避免旧逆操作/输出展开不一致。

## 结果与限制

|配置|搜索秒|四分之一转|错格/4637|超过2错帧/263|终态|
|---|---:|---:|---:|---:|---|
|原版严格搜索|11.4|见原日志|精确匹配，口径不同|不适用|未复原|
|宽64 / 动作成本0.15|2.024|160|971|166|未复原|
|宽512 / 动作成本1|20.118|87|168|17|54格复原|
|宽512 / 动作成本3|18.112|83|176|18|54格复原|
|CLI确定性复跑 / 成本1|19.951|87|168|17|54格复原|

- 527个源帧中263个通过自动预处理；其余264帧未用作搜索观测。没有人工补改颜色。
- 两组最后动作均在f464→465；其后46个接纳帧保持复原态，817次贴纸观测仅3处残差，覆盖36/54个不同贴纸。
- f525为最后接纳帧；f526因中心不足被拒绝，最后约16.7ms没有接纳观测。
- 步数预算按每个观测间隔计算，不等于物理速度硬约束。动作归属区间不是精确动作发生时刻，半转计两个基本四分之一转。
- 少数可靠性标签通过的姿态仍错投影，例如f48、f127；本次搜索显式惩罚残差，没有依据复原终态删除这些帧。
- 独立审计验证20步初态、全部输出动作、263段表置换和分数；31项回归通过。

所有改动仅本地实验分支保存，未推送远端。
