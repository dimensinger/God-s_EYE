# Housekeeping Phase 3：按生产管线归位（2026-09-13）

## 结论

本阶段没有引入新姿态、颜色或 beam-search 算法。完成的是目录归位、导入路径的机械调整，以及为了恢复现有 `run.py` 契约而选用 `GodsEYE_manual` 中已存在的 A/B 批处理版本。研发姿态线仍然与生产 Module C 隔离。

## 目录边界

- `core/`：只有 `pipeline`、A、B、C、D、`temporal` 和 `shared` 生产运行时包。
- `test/`：使用同名分类；开发版和历史版继续留在对应模块之下。
- `test/module_c_pose/development/solver_lab/`：模拟平台、亚毫秒 native polish、全根、盲对应和冻结 oracle。
- `test/temporal/history/legacy_subtree/`：原 `Vedio_beam_search/` 历史脚本和诊断资产；生产 beam 实现在 `core/temporal/`。

## 验收证据

| 验收项 | 结果 |
|---|---|
| 亚毫秒 native solver | 冻结 272 例全部通过，1904 次 warm 调用 `p95=0.512 ms` |
| 全根/projective templates | 迁移前后均 `9/9 OK` |
| 盲对应 | 迁移前后均 `5/5 OK` |
| 模拟平台 | 迁移前后逐项数值一致，均为 `21/24 = 87.5%` |
| `run.py` 仅姿态 | 使用 manual 单手视频和现有权重，完成预处理并 `exit 0` |
| `run.py` 仅 beam search | 使用 manual `output/单手` 的 67 个 PKL，加载 C6/C3 表、搜索 1 帧并 `exit 0` |
| 包结构门禁 | `11/11 OK` |

模拟平台的 87.5% 低于脚本内部 90% 目标，但它是整理前已存在且本次保持不变的基线，不是目录迁移造成的回归。原始日志和生成图归档位于工作区级 `housekeeping/20260913/`。

## 边界声明

- 未将亚毫秒、全根或盲对应接入 `run.py` 或生产 Module C。
- 未删除历史源码、模型、视频、BFS 表或诊断图。
- 旧路径下仅剩的缓存外壳已移入工作区级 `archived_cache_only/`，未删除。
- macOS arm64 native polish 二进制因 `*.so` Git 策略不入库；已另存为 `bundles/native-polish-macos-arm64-20260913.tar.gz`（SHA-256 `259599294352f459ea38b5b6aad85955c4bdfbb9ed835db67d6451590c4d6d56`），源码和构建脚本仍在 solver lab 中。
