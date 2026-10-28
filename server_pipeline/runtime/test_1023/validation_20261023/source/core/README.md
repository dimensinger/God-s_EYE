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

读取图像后先保存基础诊断，之后逐阶段写入快照；逐帧运行保留失败时可用的中间结果。
单个绘图组件异常不会阻止其他内容输出；完整绘图失败时退回原帧与状态，
图片或记录写入失败则明确报错。进程被外部强制终止时只能保留已落盘的信息。

失败帧不进入 `frame_index.txt`，诊断输出不放宽质量门槛。
`frame_timings.jsonl` 覆盖成功及失败的处理记录；`timing_summary.json` 包含失败原因统计、
已读取帧的诊断覆盖数，以及诊断开销和 C/D 计算耗时。

## 2026-10-10 生产姿态更新

默认 `PnPGeometrySolver` 现为 `Top16GeometrySolver` 的兼容入口。
A使用新定位/关键点模型；C用294912模板粗检索→4096候选→16候选→小模型修正/微调，
以可限制层数、轴与视线夹角及近零形状例外分组。高cost或低cost竞争解释拒绝进入D。
D的Lab采样、聚类/Hungarian、红橙复核保持原实现，颜色不再回头重算姿态。
固定A→B→C→D顺序、54面片编号及UNKNOWN=7保持不变。

`FrameObservation.pose_candidates` 保存完整Top16，`pose_reliability` 保存分组、cost和混淆指数。
被C拒绝的帧保留Top1用于诊断，不能只根据rvec非空判断可靠。
源帧号/时间保存在source_frame_id/source_timestamp_s。完整规则与复现命令见
[更新说明](../doc/top16_mainline_update.md)。

## 生产检测入口

`module_a_detection.KeypointDetector` 是唯一生产A入口，不接受旧YOLO权重参数。
`runtime/` 保存定位模型推理、ROI预处理、关键点解码与原图坐标恢复。
A/C共享`shared/inference_backend.py`，资源配置位于`shared/model_resources.py`。
`extensions/video_top16/frontend.py`只通过独立包名加载上述代码，避免冻结姿态包的core命名冲突。
旧YOLO检测器已归档到`test/module_a_detection/history/`。
`run.py`已移除旧批处理路径和`--kp-model`、`--batch-size`；B与D实现未改动。
