# `core` 生产运行时边界

`core/` 只放已进入当前生产管线的代码，按 `run.py` 的数据流分类：

| 目录 | 职责 |
|---|---|
| `pipeline/` | `FrameObservation`、抽象接口和 A→B→C→D 编排 |
| `module_a_detection/` | 检测框、中心点和角点 |
| `module_b_segmentation/` | 魔方可见表面掩码 |
| `module_c_pose/` | 当前生产姿态解算 |
| `module_d_state/` | 颜色、facelet 和 bitboard 合成 |
| `temporal/` | beam search、状态同步和魔方动作引擎 |
| `shared/` | 生产模块共用的几何、掩码和视频工具 |

亚毫秒、全根、盲对应、新消元模板和历史诊断不从 `core/` 导入；它们保留在 `test/module_c_pose/development/solver_lab/` 中。
