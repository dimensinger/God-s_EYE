# `GodsEYE_manual` 增量移植矩阵

`GodsEYE_manual` 不是可以整体覆盖主仓的“发布版”。以下按提交族群决定审计顺序。

| 提交/范围 | 内容 | 目标位置 | 决策 |
|---|---|---|---|
| `7cf8a6a` | 大型自包含快照、模型、UI、beam、A-D | archive/source snapshot | 保留历史，不整体 cherry-pick |
| `470cc60..8195464` | frame evaluator、center fusion、冲突 veto、run 调度变化 | A/C candidate + orchestration candidate | 高优先级逐文件审计；需真实 fixture |
| `d9bff2d..317f5a9` | simulation、1/2/3 center grid PnP、对称商、批量评分 | research/pose_solver | 保留为研究资产，不接入生产 C |
| `da6dfba` | unified image pose pipeline | Module C candidate | 只作候选；要求与当前 C 并行回归 |
| `91065ab..b950726` | 自适应候选、对应收敛与 split basin 诊断 | research/pose_solver/diagnostics | 保留实验和图，不作为入口依据 |
| 未跟踪文件 | notebook、real_image_test、render/test 脚本等 | quarantine → 按来源再分类 | 先打包/哈希，禁止遗漏或直接提交 |

## 必须独立验收的差异文件

- `run.py`：仅验证编排、失败策略、缓存与 CLI；不能用 `--help` 通过替代真实效果验收。
- `core/frame_evaluator.py`：新增候选，需要定义输出如何影响帧选择。
- `core/modules/center_fusion.py`：新增候选，需要遮挡、反光、冲突中心回归。
- `core/modules/detector_yolo.py`、`core/types.py`：涉及 A→总线契约，必须成对检查。
- `core/modules/geometry_pnp_color.py`：涉及生产 Module C，不与亚毫秒/全根/盲对应研发混合评估。
- `core/modules/unified_image_pose.py`：研究/候选入口，默认关闭。

## 升级判据

每个 manual 候选只有同时满足以下条件，才可进入对应模块的 `current`：来源提交明确、依赖闭包完整、接口兼容、固定 fixture 指标不退化、失败样例可解释、性能数据可复现。否则保留在 candidate 或 research。

