# 后端文件地图

本文档用于后续前端设计和后端维护时快速定位代码边界。

## 稳定对接边界

前端只应依赖 HTTP API：

```text
GET  /api/health
POST /api/analyze
```

不要直接读取 Python 内部模块或 `static/` 测试台实现。

## 目录职责

```text
cfop_solver/
  __init__.py       后端核心公开入口，目前只导出 analyze_formula
  analyzer.py       主分析流程：逆推打乱、CFOP 阶段、复盘教练、分支筛选、3D 帧生成
  notation.py       公式解析、x/y/z 整体转体基准面映射、物理转动编译
  cube_state.py     cubie 状态模型、贴纸朝向、层转执行
  color_scheme.py   标准西方配色、底色分析坐标
  labels.py         中文块名
  vectors.py        三维离散向量运算

docs/
  API_CONTRACT.md   前端对接契约
  BACKEND_MAP.md    本文件

tests/
  test_notation.py  公式解析与转体规则
  test_cube_state.py cubie 状态模型
  test_analyzer.py  端到端分析、分支筛选、候选诊断

static/
  临时测试台。后续正式前端可以替换，不影响后端 API。

web_app.py
  Flask API。正式前端对接时主要看这里的路由。

demo_cli.py
  命令行调试入口，主要给后端开发自测。
```

## 当前能力

已经完成：

```text
- 标准公式解析
- x/y/z 整体转体改变后续基准面
- 逆推打乱
- 主线 3D 播放数据
- C/F/O/P 阶段触发
- Cross/F2L 子目标完成时间
- 复盘问题节点
- 局部候选搜索诊断
- 可证明的推荐分支
- 未推荐候选与淘汰原因
```

未完成：

```text
- 分叉后独立继续求解到完整 CFOP 路线
- 全局最优或接近最优路线保证
- 自定义配色
- 生产级服务部署
```

## 前端展示优先级

建议正式前端按这个优先级组织信息：

```text
1. 主线 3D 播放器
2. CFOP 阶段时间轴
3. 推荐分支 playback_branches
4. 候选筛选 branch_summary
5. 复盘教练 issues
6. 收益指标 benefit_reviews
7. 操作亮点 highlights
8. 原始 JSON 调试区
```

## 重要产品边界

`playback_branches` 不是“所有搜索过的候选”，而是“通过推荐门槛的可播放分支”。

如果 `playback_branches` 里只有废步修正，不能解释为“用户公式已经最优”。必须同时查看：

```text
selected.branch_summary.candidate_search_count
selected.branch_summary.candidate_total
selected.branch_summary.rejected_candidates
```

如果这些字段显示有候选被淘汰，说明后端确实做过局部搜索，但当前版本无法证明它们是完整可推荐路线。

## 后续后端任务

下一阶段真正要做的是：

```text
问题节点 -> beam search 分叉 -> 分支独立继续求 C/F/O/P -> 筛选完整可播放路线
```

在这一步完成前，前端不要使用“最优解”这样的强文案。建议使用：

```text
推荐分支
局部候选
未推荐候选
候选筛选
当前有限搜索
```
