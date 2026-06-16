# CFOP 后端 API 对接契约

本文档面向后续正式前端。`static/` 目录只是当前测试台，不是最终 UI 结构约束。

## Base URL

本地开发默认：

```text
http://127.0.0.1:5057
```

## GET /api/health

用于前端启动时确认后端是否可用，以及当前能力边界。

响应示例：

```json
{
  "ok": true,
  "api_version": "0.3.0",
  "features": {
    "formula_input": true,
    "inverse_scramble": true,
    "cfop_milestones": true,
    "cube_rotations_change_basis": true,
    "visual_frames": true,
    "playback_branches": true,
    "candidate_diagnostics": true,
    "independent_cfop_branch_solver": false
  }
}
```

`independent_cfop_branch_solver=false` 是重要产品边界：当前后端会搜索局部候选，但尚未把每个候选独立续解成完整最优 CFOP 分支。

## POST /api/analyze

分析完整复原公式，并返回主线播放、CFOP 阶段、复盘教练、推荐分支与候选筛选结果。

请求：

```json
{
  "formula": "R U R' U' y R U R'",
  "base": "auto"
}
```

`base` 可选：

```text
auto, white, yellow, green, blue, red, orange
```

也支持中文颜色输入。第一版固定标准西方配色。

## 顶层响应字段

```text
formula             标准化后的输入公式
token_count         公式 token 数，包含 x/y/z
state_turn_count    层转步数，不包含 x/y/z
basis_turn_count    整体转体数量，即 x/y/z 数量
operation_count     当前等于 token_count，供前端显示总操作数
inverse_scramble    由复原公式逆推得到的打乱公式
final_solved        正向执行公式后是否回到复原态
visual_frames       主线 3D 帧
visual_turns        主线 3D 动画事件
selected            选中的底色/分析坐标结果
candidates          自动底色候选摘要
```

## x/y/z 语义

`x/y/z` 是整体转体：

- 不改变 cubie 相对复原状态。
- 不计入 `state_turn_count`。
- 会计入 `basis_turn_count` 和 `operation_count`。
- 会改变后续 `R/U/F/...` 的操作基准面。
- 在 `visual_frames[].view_axes` 中体现整颗魔方朝向。
- 在 `visual_turns[]` 中表现为 `changes_basis=true, changes_state=false`。

前端文案建议使用“整体转体”或“基准面改变”，不要写“只改变视角”。

## visual_frames

主线和分支都使用同一结构：

```text
token_index         当前帧序号
token               当前 token 文本
cubies              26 个 cubie 的位置与贴纸朝向
view_axes           当前整体转体后的用户基准面
main_token_index    分支帧对应的主线 token；主线帧没有该字段
```

`cubies[].stickers[].color` 使用英文颜色：

```text
white, yellow, green, blue, red, orange
```

## visual_turns

```text
token_index      对应目标帧序号
token            token 文本
changes_state    是否改变 cubie 相对状态
changes_basis    是否改变后续操作基准面
axis             旋转轴，仅有动画事件时存在
layers           被转动层，仅有动画事件时存在
turns            1 / -1 / 2
```

层转：`changes_state=true, changes_basis=false`。

整体转体：`changes_state=false, changes_basis=true`。

## selected.milestones

CFOP 四阶段完成点：

```text
C    Cross 完成
F    F2L 完成
O    OLL 完成
P    完全复原
```

每个完成点结构：

```text
token_index
turn_index
token
phase
```

阶段是首次触发制。如果某阶段被同步完成或 skip，也会按状态事实记录。

## selected.playback_branches

只放“可播放、通过推荐门槛”的分支。

重要：没有出现优化分支，不等于公式已经最优。请同时读取 `selected.branch_summary`。

分支字段：

```text
id
kind                  exact_replacement / exploration
title
start_token_index
end_token_index
original_formula
replacement_formula
saved_turns
final_solved
reason
deltas
visual_frames
visual_turns
repair
```

当前稳定分支类型：

```text
exact_replacement
```

表示废步合并或空操作替换，可以接回主线。

`exploration` 只会在候选路线通过复原门槛时出现。当前版本大多数局部候选会被放入 `branch_summary.rejected_candidates`，而不是作为推荐分支展示。

## selected.branch_summary

前端必须展示或至少在调试区保留这个字段，否则用户会误以为“没有推荐分支 = 已经最优”。

```text
recommended_count          推荐分支总数
exact_replacement_count    废步修正分支数
discarded_count            后端淘汰的候选/节点数量
discarded_reasons          淘汰原因计数
candidate_search_count     启动局部搜索的窗口数
candidate_total            搜到的局部候选数量
rejected_candidates        搜到但未推荐的候选摘要
message                    总结文案
```

常见淘汰原因：

```text
candidate_not_solved   替换后未能在当前有限搜索内补全到复原
no_better_candidate    该窗口没有找到更高指标候选
no_candidate_search    该节点未启动局部候选搜索
```

`rejected_candidates[]` 不应设计成可播放推荐分支。它是诊断信息，用来告诉用户“系统确实搜过，但还没有能力证明这条路线可作为完整推荐”。

## selected.coach

复盘教练数据：

```text
issues           负向问题节点，优先展示
highlights       正向事实陈述，建议弱化展示
benefit_reviews  C->F / F2L / F->O 收益指标
timeline_tags    时间轴标签
summary          统计摘要
```

产品优先级建议：

```text
1. issues
2. playback_branches
3. branch_summary.rejected_candidates
4. benefit_reviews
5. highlights
```

## 错误响应

公式语法错误或不支持底色：

```json
{
  "error": "unknown move token 'Q'"
}
```

HTTP 状态码：`400`。

未知服务端错误：

```json
{
  "error": "analysis failed"
}
```

HTTP 状态码：`500`。

## 前端集成建议

- 主播放器使用顶层 `visual_frames` / `visual_turns`。
- 点击推荐分支时，切换到对应 branch 的 `visual_frames` / `visual_turns`。
- 时间轴中 `x/y/z` 显示为“整体转体”，不要归类为普通层转。
- 推荐分支区域只展示 `selected.playback_branches`。
- 候选筛选或调试区域展示 `selected.branch_summary`，避免用户误解优化搜索结果。
- “最优解/更优解”文案要谨慎。当前后端只能说“推荐候选”“局部候选”“未推荐候选”，不能声称全局最优。
