# CFOP 魔方求解判定后端

这个目录是 CFOP 求解判定与复盘教练的后端对接包。`static/` 里的页面只是测试台，后续正式前端可以直接调用 `web_app.py` 提供的 API。

## 当前范围

- 输入完整复原公式，空格分隔标准魔方记号。
- 支持 `U D F B R L`、`2`、`'`、`x y z`、宽层 `Rw/r`、夹层 `M E S`。
- `x y z` 是整体转体：不改变 cubie 相对状态，但会改变后续公式基准面，并在 3D 帧中体现整体朝向。
- 系统通过复原公式逆推打乱公式，再正向播放复原公式。
- 自动判定 CFOP 四阶段：C / F / O / P。
- 追踪 Cross 4 条棱和 F2L 4 个槽的完成时间。
- 输出推荐分支、废步修正、局部搜索候选和候选淘汰原因。
- 第一版固定标准西方配色：白黄相对、绿蓝相对、红橙相对。

暂未完成：真正的“分叉后独立继续求解到最优 CFOP 路线”。当前推荐分支只展示能证明可播放、可复原的路线；未通过门槛的局部候选会进入 `branch_summary.rejected_candidates`。

## 判定标准

- C / Cross：底色 4 条棱归位，且侧色与中心块对齐。
- F / F2L：Cross 已完成，四组 F2L 槽全部归位。
- O / OLL：F2L 已完成，顶层颜色全部朝上，不要求顶层排列正确。
- P / PLL：OLL 已完成，整 cube 复原。

阶段是里程碑触发制：一旦某阶段条件首次成立，就进入下一阶段，不做“破坏已完成阶段”的逐步弹窗提示。

## 运行

```powershell
python demo_cli.py "R U R' U'"
python demo_cli.py "R U R' U' y R U R'" --json
python demo_cli.py "R U R'" --base white
```

## 浏览器测试窗口

```powershell
& 'D:\魔方打乱识别\.venv\Scripts\python.exe' web_app.py
```

然后打开：

```text
http://127.0.0.1:5057
```

## 前端对接

详见 [docs/API_CONTRACT.md](docs/API_CONTRACT.md)。

核心接口：

```text
GET  /api/health
POST /api/analyze
```

正式前端优先使用 `POST /api/analyze` 返回的这些字段：

- `visual_frames` / `visual_turns`：3D 播放。
- `selected.milestones`：C/F/O/P 阶段完成点。
- `selected.playback_branches`：可播放推荐分支。
- `selected.branch_summary`：搜索统计、淘汰原因、未推荐候选。
- `selected.coach`：复盘教练问题、收益指标、时间轴标签。

## 结构

```text
cfop_solver/
  notation.py      公式解析、x/y/z 整体转体基准面映射、逆公式
  cube_state.py    离散 cubie 状态和贴纸朝向
  color_scheme.py  标准配色和分析坐标
  analyzer.py      CFOP 阶段与子目标判定
  labels.py        中文色块标签
demo_cli.py        命令行原型
web_app.py         后端 API + 浏览器测试窗口
docs/              前端对接文档
static/            临时测试台，不作为最终前端设计约束
tests/             单元测试
```
