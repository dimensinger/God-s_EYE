> 当前分支的服务器完整解算管线见 **[server_pipeline/README.md](server_pipeline/README.md)**。
> 版本为实际部署的 **0.9＋area100**，含独立CLI、完整服务端源码、模型及姿态资产恢复工具。下面保留原仓库说明。

# Rubik’s Cube Perception

本分支新增 [v3 本地迭代存档与运行说明](versions/v3/README.md) 和 [相对上次拉取的完整变更表](versions/v3/CHANGES_FROM_UPSTREAM.md)。冻结 v3 与后续 v3r2 实验分别保存；下面的说明对应原上游通用入口。

## 唯一生产管线

`main` 使用已在 Linux 验收、并在 Mac ARM64 对齐验证的完整视频管线：

视频解码 → L192 定位 / neck_mild320 关键点 → confidence50 有效观测 → 完整 family 姿态解算（unwrapped）→ top1/full5 物理验收 → edition3 分割1280及去padding → Linux验收版颜色CNN → 容错束搜索。

`run.py` 是统一入口；`run_latest.py` 是同一实现的兼容名称。两者不再选择旧 Top16/颜色统计生产路径。历史实现保留在 Git 历史、实验记录和当前运行依赖的冻结源码中。

## Mac 安装与运行

需要 Python 3.12、Xcode command-line tools，以及用户提供的完整离线资源。主进程和姿态进程必须使用独立环境；不要用旧 Python3.11 单环境代替。

```sh
python3.12 -m venv .venv-latest-mac-main
python3.12 -m venv .venv-latest-mac-pose
.venv-latest-mac-main/bin/python -m pip install -r extensions/latest/requirements-macos-main.txt
.venv-latest-mac-pose/bin/python -m pip install -r extensions/latest/requirements-macos-pose.txt

.venv-latest-mac-main/bin/python run.py /path/to/video.MOV \
  --assets /path/to/assets \
  --pose-python .venv-latest-mac-pose/bin/python \
  --scramble "INITIAL SCRAMBLE" --s0-frame 0 \
  --focal-mm 14 --sensor-h-mm 24 --output output/new-run
```

Linux 的独立环境、资源布置及校验方法见 [完整运行说明](extensions/latest/README.md)。颜色模型固定为 Linux 成功验收的 `ac63e9fc…`；分割只使用 `seg_best_edition3.pt`。缺资源、哈希不符或运行失败时停止，不回退旧管线。

当前验证范围为 CPU、显示方向1080×1920。14/24是本次视频沿用的近似内参，不是通用实测标定。每次输出到新目录；`--output-dir` 是 `--output` 的兼容别名。旧入口的 `--color-mode`、人工补改与跳过处理参数不属于新生产入口。

## 验收与版本差异

`yyf7.5.MOV` 完整527帧、225个接纳观测、83个原始动作，独立重放54/54，正规化动作与参考一致；束宽512、深度3和门控保持Linux版本。

主/姿态环境的依赖版本影响解码像素、定位、姿态和颜色接纳结果，不能只复制算法源码。详细对照、失败尝试及已知局限见 [Linux–Mac 对齐报告](test/latest_integration/LINUX_MAC_PARITY_20261021.md)。该单视频成功不代表跨场景泛化已经验证。

网页练习界面的后端仍是独立接入点；本次统一的是完整视频生产入口，未自动替换正在运行的网页服务。

## 代码与数据约定

`core/` 提供共享观测、几何、颜色与时序模块；`extensions/latest/` 固定新姿态源码、资源清单及跨平台启动；`test/` 与 `experiments/` 保留回归和历史证据。旧目录名或类名不代表仍存在第二个生产入口。

54个色块的编号、六色ID和 `UNKNOWN=7` 不变。大型资源、视频和运行输出不进Git；仓库已跟踪的小型颜色ONNX是资源清单固定的一部分。
