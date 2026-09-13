# Housekeeping Phase 1 基线报告（2026-09-13）

## 结论

本轮只建立可恢复基线、模块地图和迁移门禁，不替换任何算法，也不把姿态研发线接入总入口。

- 当前主研发基线：`rubiks-cube-perception@1ac262a`。
- 当前整理分支：`housekeeping/run-map-v1`，位于独立 worktree。
- `GodsEYE_manual@b950726` 是模块候选来源，不是整体正确版本。
- 亚毫秒、全根、盲对应与 D4 对称约简继续作为独立姿态研发线；不得被 `run.py` 默认导入。
- 原主工作树保持原状。盘点时有 120 个状态项，不能合成一个语义不明的大提交。

工作区级恢复资料位于 `../housekeeping/20260913/`：三个仓库的 Git bundle、完整 `.git` 元数据归档、主仓 tracked 改动二进制补丁、模型哈希、大文件和符号链接清单。

## 已确认的风险

### `run.py` 不是已验收的真值入口

在干净的 `1ac262a` worktree 中执行：

```text
conda run -n cube_visualization python run.py --help
ModuleNotFoundError: No module named 'beam_core'
```

原因是 `core/beam_core/__init__.py` 仍使用 `from beam_core...` 的旧绝对导入。系统 Python 还缺少 `av`。因此目前只能说 `run.py` 描述了预处理→束搜索→可视化的意图，不能把“文件存在”或“静态依赖可达”当成总管线可运行的证据。

同一环境下 `GodsEYE_manual/run.py --help` 可以启动，但这只是入口导入烟测通过，不代表真实视频效果、姿态精度或状态解算正确。

### Git 历史不能只靠 bundle 保护

主仓 `.git` 有约 1.56GiB 松散对象和数千个不可达对象；`git bundle --all` 不包含不可达对象。Phase 1 已额外保存完整 `.git` 元数据归档。未运行 `git gc`、`prune` 或对象删除。

### 大资源与代码混放

主仓约 25GiB 位于 `models/sd2_inpainting/`，含 ckpt、safetensors、bin、fp16/full 等多种格式及未完成下载；它们不应依据名字直接去重。BFS 表约 700MiB，检测/分割权重在主仓与 manual 中存在内容相同副本。所有资源先按 SHA-256 登记，Phase 1 不移动。

### 路径耦合

工作区存在指向 legacy 视频/BFS 表的符号链接，以及若干脚本硬编码绝对路径、旧目录名和不存在的 `rubiks-cube-perception copy`。迁移前必须逐项改成配置或资源注册表，不能先移动后补路径。

## 主仓脏工作树分类

盘点时的 120 项状态按路径初分：

| 类别 | 数量 | 处理原则 |
|---|---:|---|
| beam-search 迁移 | 54 | 单独审计；验证旧/新 import 和输出一致后再提交 |
| 生成物/媒体 | 26 | 不进入源码提交；后续归档并登记 |
| 测试与诊断 | 18 | 按生产回归、研究实验、一次性诊断拆分 |
| 未分类待人工审计 | 12 | 不移动、不猜测 |
| Module D | 3 | 模块级差异审计 |
| Module C | 2 | 生产 C 与研发姿态线严格分开 |
| 文档/交接 | 2 | 归档到 docs/handoffs 或更新为现行文档 |
| Module A | 1 | 与 manual 候选逐文件比较 |
| Module B | 1 | 与 mask/refine 回归一起验证 |
| 姿态研发 | 1 | 保留在隔离 research 区，不接入入口 |

机器可读明细在工作区级 `inventory/main_dirty_classification.csv`。

## Phase 2 门禁

1. 先修复且只修复干净分支的包导入，使 `run.py --help` 与 import smoke test 通过；这不等同于算法验收。
2. 建立一组极小的端到端 fixture，冻结输入视频片段、模型 SHA、配置和输出 schema。
3. A/B/C/D/temporal 每个模块分别比较主仓、manual 和脏工作树候选，禁止整体覆盖。
4. 只有候选通过模块契约、固定 fixture 和性能回归，才能成为 `current/`。
5. 姿态 R&D 的升级门槛至少包括：无噪声 100% GT recall、含噪声召回/误差曲线、有限根诊断、未知对应覆盖以及独立 benchmark；未通过时保持 research-only。
6. 所有真实移动先写 relocation manifest，移动后复算哈希并验证符号链接与 import。

## 本轮未做

- 未删除、重命名或移动现有项目文件；
- 未修改原主工作树；
- 未合并 `GodsEYE_manual`；
- 未修复或美化 `run.py`；
- 未运行真实视频端到端验收；
- 未清理模型副本、输出、Git 对象或 legacy 仓库。

