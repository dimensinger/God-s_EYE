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

## 逐帧基线诊断

`run.py --diagnostics` 使用 `pipeline/diagnostics.py`，将诊断输出与可靠帧筛选分离。
每个成功读取的帧都会生成 `diagnostics/f<帧号>_diag.jpg` 和同名 JSON。
图片展示原帧、已有检测/掩码/位姿/颜色及停止阶段；未获得的字段显示 N/A。
JSON 保存阶段记录、异常堆栈、重算快照和可用中间数据。

读取图像后先保存基础诊断，之后逐阶段写入快照。C/D 子进程异常退出时，
主进程恢复最后一次已写入的快照并生成兜底图；无法获得原图时使用明确标记的占位图。
单个绘图组件异常不会阻止其他内容输出；完整绘图失败时退回原帧与状态，
图片或记录写入失败则明确报错。进程被外部强制终止时只能保留已落盘的信息。

失败帧不进入 `frame_index.txt`，诊断输出不放宽质量门槛。
`frame_timings.jsonl` 覆盖成功及失败的处理记录；`timing_summary.json` 包含失败原因统计、
已读取帧的诊断覆盖数，以及诊断开销和 C/D 计算耗时。
