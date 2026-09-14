# Housekeeping Phase 4：原脏工作树收敛与主开发目录切换（2026-09-14）

## 目标

在不删除任何源码、资源、输出或 Git 历史的前提下，收敛原 `color-aware-solver@1ac262a` 工作树的 120 个状态项，并把 Phase 3 整理版变为 `rubiks-cube-perception/` 的正式开发基线。

## 120 项脏状态的处理

- 原 `Vedio_beam_search/` 的 46 个删除项已在 Phase 3 以原样内容收入 `test/temporal/history/legacy_subtree/`。
- `core/beam_core`、`core/engine` 的包导入迁移已在 Phase 2/3 收入 `core/temporal/`。
- 与 `GodsEYE_manual` 字节一致的可追溯生产改动已迁入新边界：Module C 的 `cube_mask/unreliable_layers`、Module D 的 R/O 诊断版、VideoReader 的视频流判断，以及 beam 的 R/O 忽略回退。
- 原工作树中更新过的颜色标注、Module D 诊断、单帧姿态和 beam 影子工具已收入对应 `test/<module>/development/`。
- 未验证的 batch-preprocess 代码、一次性真实视频诊断和原 `scripts/` 快照收入对应 `history/dirty_workspace_20260913/`，不进入生产 import 路径。
- 大型视频、PKL、诊断图、日志和旧 archive 不入 Git；保持原样移入工作区级 `housekeeping/20260914/dirty_payload/`。

## 生产代码选择原则

`GodsEYE_manual` 仍不被整仓覆盖。只移植与原脏工作树相同、且能通过当前 `run.py` 验收的模块改动。Phase 2 建立的正式包导入、轻量 beam `__init__`、无 `sys.path` 运行时边界和 `table_store` 继续保留。

## 验收

| 验收项 | Phase 4 结果 |
|---|---|
| 包边界/契约 | `11/11 OK` |
| 全根 | `9/9 OK` |
| 盲对应 | `5/5 OK` |
| 亚毫秒 native solver | 272/272，1904 warm calls，`p95=0.575 ms`，无 retry/fallback |
| 模拟平台 | 与原基线逐项一致，`21/24 = 87.5%` |
| `run.py` 仅姿态 | manual 单手视频，4 个可靠帧，正常 `exit 0` |
| `run.py` 仅 beam | manual 67 PKL + C6/C3 表，完成单帧搜索，正常 `exit 0` |

模拟平台的 87.5% 是整理前已存在的基线失败，本阶段没有将它伪装成 90% 通过。beam smoke test 中 R/O 回退正常执行但未命中，搜索结果为 `solved=False`，符合“不报错、不必跑完整视频”的验收口径。

## 已完成的切换

1. 原脏源码已冻结为 `archive/pre-phase4-dirty-20260914@9c43b95`。
2. 大型未跟踪输出已原样移至工作区级 `housekeeping/20260914/dirty_payload/`，未删除。
3. 正式开发目录恢复为 `/Users/tcy/Documents/God_s_EyE/rubiks-cube-perception`，分支为 `development/current`。
4. 已从正式目录再次完成全部验收；其中亚毫秒 warm `p95=0.555 ms`。
5. 独立 `worktrees/housekeeping-run-map-v1` 仍作为切换回滚保险，暂不删除。
