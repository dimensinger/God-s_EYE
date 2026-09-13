# Housekeeping Phase 2：可重写运行边界

> 历史阶段记录：其中的“新运行壳”建议已被 Phase 3 的最终决策取代。Phase 3 保留现有 `run.py`，不新写管线。

## 本阶段结论

Phase 2 没有尝试把 `GodsEYE_manual` 变成主版本，也没有选择新的 A/B/C/D 算法。完成的是一层可重写基础：Python 包可以正常导入，CLI 可以在没有模型、BFS 表和视频的情况下加载，A→B→C→D 的总线与顺序已有自动门禁。

代码检查点：`a7e08c0 refactor: establish stable runtime package boundaries`。

## 结构修复

1. 把 `core/beam_core` 和 `core/engine` 内残留的 `beam_core.*`、`engine.*` 顶层导入统一为正式 `core.*` 包路径。
2. 删除 `core/` 内全部 `sys.path` 注入。核心包不再依赖调用脚本碰巧修改搜索路径。
3. 将 `core/beam_core/__init__.py` 改为延迟导出。导入一个 solver 不再隐式加载视频、姿态、可视化和可选求解器。
4. `run.py` 延迟加载 `VideoReader`；`--help` 不再要求 PyAV、模型、查找表或视频存在。
5. 将生产 solver 对未提交 `scripts/table_query.py` 的依赖改为正式运行时模块 `core/beam_core/table_store.py`。BFS 表 action code 顺序被明确固定。

这些变更不修改姿态、颜色、beam 评分或动作置换算法。

## 自动门禁

`test/pipeline/structure/` 使用标准库 `unittest`，不新增 pytest 依赖，包含 11 项测试：

- `FrameObservation` 必需字段；
- A/B/C/D 抽象接口签名；
- A→B→C→D 顺序、共享同一个 observation 的副作用语义；
- 6 中心、8 角、54 facelet、UV 轴和轴映射维度；
- 三个旋转轴在零 morphology 时与静态几何完全一致；
- body facelet 顺序及颜色 ID `U/R/F/D/L/B = W/R/G/Y/O/B`；
- 六个基本动作与逆动作恢复原状态；
- beam package 轻量导入且不加载 PyAV；
- `core/` 不允许旧顶层 import 或 `sys.path` 修改；
- BFS 表格式和 action code 路径重建；
- `run.py --help` 的无资源烟测。

系统 Python 3.9 和 `cube_visualization` Python 3.11 均为 `11/11 OK`。

运行命令：

```bash
python3 -m unittest discover -s test/pipeline/structure -v
```

## 仍未通过的产品级事项

- 没有运行真实视频 A→B→C→D→beam→MP4；隔离 worktree 没有挂载模型和 BFS 表。
- 没有证明当前 `run.py` 的采样、缓存、失败处理和人工介入策略正确。
- 没有比较 main/manual 的识别精度或状态解算结果。
- 没有选择生产 Module C；亚毫秒、全根、盲对应、D4 仍为 research-only。
- `cube_visualization` 环境同时加载 OpenCV 和 PyAV 时报告两套 FFmpeg AVFoundation 类冲突。当前能导入 PyAV，但正式视频回归前必须单独处理或确认无崩溃。
- 旧 `Vedio_beam_search/` 测试仍使用历史顶层 import 和旧资源路径；它们是迁移来源，不是本阶段的新回归套件。

## 下一阶段：先建立新壳，再逐模块重写

推荐不再把“找出哪份文件更新”作为主任务，而是建立薄的新运行壳：

1. 定义版本化输入/输出 schema：检测点集、候选姿态集合、颜色观测、时序状态和失败原因。
2. 建立资源注册与 `doctor`：模型/BFS 表/视频路径、SHA、依赖版本和设备能力均显式报告。
3. 建立 3–5 个极小冻结 fixture：无模型的合成 fixture，以及预缓存 A/B 输出的真实帧 fixture。
4. 把 A、B、C、D、temporal 分别放进 adapter 后逐个重写；每个模块只通过 schema 连接。
5. C 的新接口应允许返回候选集合与诊断量，而不是强迫全根/盲对应研发过早坍缩成单解。
6. 新壳达到端到端验收后，再决定旧 `run.py` 是降级为兼容入口还是完全替换。

这一路线允许各模块开发完成后重新整合，同时避免再次依赖某个历史快照的目录结构。
