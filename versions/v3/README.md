# GodsEye v3 本地迭代存档（2026-10-25）

独立分支：`codex/pipeline-v3-20261025`。对比基准为上次拉取的 `ytc_color_identfy1022` 提交 `7b99496dfff9f46b5d7b694eec058431d8f01e02`。

本次保存现有代码和配置，不执行新一轮视频实验。完整变更见 [CHANGES_FROM_UPSTREAM.md](CHANGES_FROM_UPSTREAM.md)。

## 版本边界

| 保存内容 | 入口/位置 | 已有结果 |
| --- | --- | --- |
| 冻结 v3，默认存档 | `workspace/test_1023/v3_20261024_13p24/launch_workflow.py` | 8.88：54/54；13.24：32/54 |
| v3r2 后续实验模块 | `workspace/test_1023/v3r2_20261024_13p24/` | 后续表面可见性、物理动作表的缓存回放：13.24 为 51/54 |
| 51/54 的实际回放入口 | `workspace/test_1023/diagnosis_13p24_20261024/search_physical_probe.py` | 输入为 `pose_colors_surface/rows.jsonl`；搜索 77.027 秒，676 接受帧 |

**v3r2 的普通 `launch_workflow.py` 不等同于后续 51/54 的组合实验。** 后者另用了独立刚体标定、留出样本噪声、表面遮挡修正及完整动作表。目前尚无这一组合从原视频全部重跑达到 54/54 的证据。该限制必须随版本一起保留。

上游根目录的通用入口保留。使用 v3 时应按本页恢复独立运行目录；不能仅执行根目录 `run_latest.py` 就认为启用了这些改动。

## 内容

- `source_overlay/`：相对上次拉取有实质差异的 16 个共享源文件；`shared_source.patch` 提供完整逐行对比。
- `workspace/`：冻结运行脚本、必要配置、A 模型及其网络结构/预处理；保持当时的相对目录结构。
- `history/`：v1、v2、v3 原版本日志及 v3 冻结记录。
- `reference_results/`：已有结果、标定、计时及实验验证记录。这里的焦距均为历史结果，运行时仍重新标定。
- `source_manifest.json`：各复制文件的来源、原文件摘要、归档文件摘要；文本统一 UTF-8/LF，二进制逐字节保留。
- `dependencies.json`：定位、关键点、分割、颜色及本地库的身份与外部资源路径。

包含新的 `color_A_four_videos_seed42.pt`（44,617 字节）。不重复上传上游的大型姿态资源、搜索表及 Python 环境；不上传视频、逐帧缓存、人工改色或重画 mask。实验动作表可由随附 C++ 源码生成。

## 恢复与运行

要求 Linux x86_64 / WSL，具备原来的 main/pose Python 环境及完整冻结资源。具体包要求沿用 `extensions/latest/requirements-main.txt` 和 `requirements-pose.txt`。本归档仍依赖这些资源，不能单靠本目录在任意机器一键运行。

提供 `restore_workspace.py`，在全新目录中复制归档、应用共享源文件，并替换旧工作区绝对路径。可从已有工作区链接大型资源和视频；不覆盖已有目录，不启动解算：

```bash
python versions/v3/restore_workspace.py \
  --destination /mnt/d/Projects/other/GodsEye_v3_restored \
  --assets-workspace /mnt/d/Projects/other/GodsEye
```

脚本输出冻结 v3 的启动命令。归档中的默认案例是 13.24（视频文件 `0ecc9b8d566f48d53bc2e21e904dc04c_raw.mp4`，实际解码 969 帧），打乱保存在案例目录 `scramble.txt`。若更换视频，必须同步案例信息、预解码/启动脚本的输入路径和打乱，并重新生成缓存与内参，不能复用 `reference_results` 的相机矩阵。

CPU 实现选择当前允许集合中编号最前的 8 个逻辑 CPU。**调用前必须由主机确认这 8 个编号属于性能核**；现有代码不能自动识别不同机器的性能核/节能核。8 个逻辑 CPU 通常对应本次机器的 4 个物理性能核，不等于 8 个物理核。

如需重编译精确搜索库，在对应运行目录执行：

```bash
g++ -O3 -shared -fPIC exact_search.cpp -o exact_search_kernel.so
```

`v3r2` 使用同一库源文件，可从冻结 v3 目录复制编译。物理动作表入口为 `diagnosis_13p24_20261024/build_physical_flicks.py`，它会重新生成五层表并核对所有父子排列。

## 本次打包验证

检查 Python 语法、文件清单、颜色模型身份、恢复目录与原始路径替换，验证时间深度计算和现有冻结核心文件身份；不重跑视频。验证结果写入 `publication_checks.json`。人工颜色核对仍处于暂停状态。
