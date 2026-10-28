# 0.5 ms 级固定对应全根求解器：独立复核与纳入记录

日期：2026-09-11。

## 结论

同事提交的三变量射影消元版本通过独立复核，已纳入当前
`color-aware-solver` 分支。它在当前 Apple Silicon Mac 上对固定对应的四角
`0C+4V` 方程保持全部 32 个复根，并达到 warm p95 小于 1 ms。

这个结论只覆盖“已构建七式系统、固定角点身份、加载好模板与原生精化库”的全根
核心。它不是未知对应、拆分两个角度、姿态恢复、冗余点验证或 Module C 整帧耗时。

## 输入与信任边界

- 评审包：`GodsEye_pose_0p8ms_20260911.zip`
- 包 SHA-256：`3098f1087f889b76106c50cc0d642bc6943fa4e9b80bc53ac028c53ff270e879`
- 随附 README SHA-256：
  `06dceba5d3998419ccc2e627cd8b0422cedd4f3d38df40f9f2dc579076459460`
- README 中的运行命令和性能数据仅作为待验证陈述；验收以解包后的源码、冻结 oracle
  和本机重新编译结果为准。
- 包内清单校验通过，98 个受清单约束的文件哈希全部一致。

没有整体覆盖仓库。只纳入求解器、生成器、原生精化源码、测试、冻结模板和 oracle；
包内与当前工作区不同的 `core/` 文件、Windows DLL、缓存和字节码均未纳入。

## 正确性复核

| 检查 | 结果 |
|---|---:|
| 固定四变量模板单元测试 | 6/6 |
| 射影模板单元测试 | 9/9 |
| 冻结同伦 oracle 重放 | 272/272 |
| 冻结根集合最大归一化误差 | `1.3540182708701222e-12` |
| 七式过滤后最大集合误差 | `1.2973567900834348e-13` |
| C99 内核对照案例 | 272/272 |
| C99 根集合最大误差 | `5.30123580384322e-12` |
| 非法输入拒绝 | 通过 |

本机回归还覆盖 1088 个独立随机留出案例，真值召回 1088/1088；每例输出 32 根，
没有触发四变量固定回退或动态消元回退。最大真值误差为
`9.165538597857034e-9`，低于 `1e-7` 验收阈值。

## 本机性能复核

环境：macOS 26.5 arm64，Python 3.11.15，NumPy 2.4.6，SciPy 1.17.1，
Apple clang 21；BLAS/OpenMP 相关线程均限制为 1。原生库从 C99 源码重新编译。

| 数据 | warm 调用 | p50 / ms | p95 / ms | p99 / ms | 最大值 / ms |
|---|---:|---:|---:|---:|---:|
| 冻结 272 例 × 10 | 2720 | 0.3660 | **0.5030** | 0.6300 | 0.8214 |
| 留出 1088 例 × 7 | 7616 | 0.3707 | **0.5075** | 0.6947 | 2.2461 |

计时入口为 `solve_projective_template_full(system, bank=loaded_bank)`。包含路由、
固定消元、特征分解、32 根恢复、C/Python 边界、Newton 精化和完整性检查；不包含
像素到方程、模板/动态库首次加载、七式过滤、Kabsch/PnP 姿态恢复和对应假设生成。

## 纳入时修正

原包在非 Windows 平台将动态库命名为 `cube_polish.so`，会与 Python 桥接模块
`cube_polish.py` 发生同名导入冲突。非 Windows 构建和加载默认名已改为
`cube_polish_native.so`；Windows 仍使用 `cube_polish.dll`。原生二进制与构建元数据
保持本机生成并由 Git 忽略。

## 复现

```bash
conda activate cube_visualization
python test/positionSolve/native/build_cube_polish.py
python test/positionSolve/test_cube_2x2_fixed_templates.py
python test/positionSolve/test_cube_2x2_projective_templates.py
python replay_frozen_oracle.py

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python test/positionSolve/benchmark_cube_2x2_projective_templates.py \
  --repeats 10 --output test/positionSolve/output/projective_recheck.json
```

## 下一步

阶段 D 的固定对应生产模板完成。下一阶段进入 E：在完整 1632 个跨层注入对应上
建立未约简基线，再逐项加入 D4 轨道、跨层距离不变量和共享计算；每一步都必须证明
真值候选集合不变。固定对应的 0.5 ms 结果只能作为每个假设的求根成本，不能直接
外推为未知对应整管线耗时。
