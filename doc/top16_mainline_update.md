# Top16 姿态解算与可靠帧识别并入主管线（2026-10-10）

主管线 checkout 为 `rubiks-cube-perception` 的 `development/current`。新解算代码来源为同事分支 `feature/video-top16-baseline-20261008`（`74c28d0`），在 `extensions/video_top16` 保留冻结算法和第三方许可，由生产 Module C 封装调用。模型、候选库和本机 native 动态库位于本 checkout 的 `models/video_top16`；默认运行不依赖另一个 checkout 的代码。

## 运行流程和兼容约定

视频使用现有 PyAV 的 HLG→SDR 色彩转换，并应用视频 display matrix 的旋转方向。A使用新 OpenVINO 定位器和关键点模型；B保留现有YOLO分割；C以匿名中心点、角点检索294912模板，4096粗候选筛至16，再由小模型修正和几何微调。每帧保留cost排序的Top16，可靠性检查后向D提供Top1的rvec、tvec、axis、theta1/2。

C不再依赖Hough、掩码膨胀、有色中心PnP或颜色驱动的姿态重算。当前新C没有中心颜色识别环节。按用户最终确认，D原有Lab采样、聚类/Hungarian、红橙复核全部保留，不另换KNN。颜色与物理面布局仍由D确定。魔方边长3、54面片编号、颜色ID0–5/UNKNOWN=7及bitboard约定保持不变。

A→B→C→D顺序不变；C拒绝的帧不进入D，但保存Top1诊断。正式数据总线新增 `pose_candidates`、`pose_reliability`、`source_frame_id`、`source_timestamp_s`。`PnPGeometrySolver`兼容名称现在直接指向`Top16GeometrySolver`；时序模块的重新感知入口也使用同一C。旧求解函数保留作历史实验，没有生产调用。

冻结算法内部有另一个同名core包，故在常驻独立Python工作进程中加载，避免污染主管线包。主管线本次逐帧运行，不启用独立实验入口的AFE选帧或定位插值。新A的实现位于`core/module_a_detection/runtime/`，生产入口为`KeypointDetector`。已删除`--kp-model`、`--batch-size`及旧批处理入口，旧YOLO检测器只在`test/module_a_detection/history/`。

## 可靠帧规则

每个候选根据实际一对一匹配的关键点确定可限制层：两个外层分别需要至少一个角点；中层需要至少一个离轴中心点，轴上的上下中心不提供中层角度约束。可限制层数为0–3。

视线取相机到魔方中心的方向，即归一化tvec；旋转轴为相应body轴经rvec变换后的相机空间方向。二者夹角取锐角，忽略轴正负。普通解释按可限制层数相同且组内夹角最大跨度≤12°分组，按cost顺序构建。

近零例外：两个候选的两个层转角均满足绝对值≤7.5°，匹配观测集合相同，完整8角点和6中心点的匿名一对一相机空间RMS都≤0.12魔方边长，则可以忽略层数和轴夹角差异合并。几何比较包含平移差异；以该组最低cost候选为固定锚点，避免连续小变化串联合并。

分组后，s1为最优组cost，s2为第二组cost，混淆指数 `C=exp(-(s2-s1)/1)`；只有一组时C=0。拒绝规则：

- Top1 cost >30；或
- 第二组cost ≤5，且C≥0.8。

这些是600帧实验的经验阈值。分组是观测解释的近似判据，不保证Top16含真解，也不能证明形变、错点或颜色状态正确。门控不改变Top1排序，不用颜色寻找替代姿态。

D之后保留有效中心颜色数至少2的检查；中心颜色必须支持合法的24种整体旋转布局，而不是要求匿名body-frame恰好等于标准颜色朝向。角点与完整动态模型的一对一像素RMS≥25px也拒绝。拒绝理由写入逐帧JSON。

## 模型与环境

资源目录（整个models目录不入Git）：

```text
models/video_top16/
  weights/locator/detector.xml + detector.bin
  weights/keypoints/neck_mild_fp32.xml + neck_mild_fp32.bin
  library/core.npy + xy.npy + mask.npy + manifest.json
  adjuster/best.pt
  native/cube_polish.so (Windows: cube_polish.dll)
  asset_manifest.json
```

`GODSEYE_TOP16_ASSETS`可配置完整资源目录。主管线环境安装根requirements；独立pose环境安装 `extensions/video_top16/requirements.txt` 的固定版本，通过 `--pose-python`或`GODSEYE_POSE_PYTHON`指定。默认优先使用主管线目录的 `.venv-video/bin/python`（Windows为Scripts/python.exe），不存在才使用当前Python。本次已将验证过的隔离环境复制到主管线本地，代码、模型和姿态依赖不再依赖测试分支checkout。验收最初显式使用测试分支的解释器，相同依赖环境迁入后以固定观测回放验证。

本机native库已由源码编译；其他机器需要相应平台的库，不能直接使用Windows DLL。在macOS可执行：

```bash
python extensions/video_top16/frozen/handoff_20260910/rubiks-cube-perception/core/pose/algebra/native/build_cube_polish.py \
  --cc /usr/bin/clang --output models/video_top16/native/cube_polish.so
```

## 600帧实际验收

输入 `IMG_1912.MOV` 从3秒开始，局部帧0–599对应源帧180–779，时间3.001667–12.991667秒。显示分辨率1080×1920，估算K为 `[[1280,0,540],[0,1280,960],[0,0,1]]`，畸变设为零。这是焦距估计，不是实测标定。

复现命令（新输出目录，避免混入旧PKL）：

```bash
/opt/anaconda3/envs/cube_visualization/bin/python run.py /Users/tcy/Downloads/IMG_1912.MOV \
  --start-seconds 3 --max-frames 600 \
  --camera-json test_Vedio/camera_IMG_1912_estimated.json \
  --pose-python /Users/tcy/Documents/God_s_EyE/rubiks-cube-perception/.venv-video/bin/python \
  --output-dir ../top16_test_runs/IMG_1912_3-14s_20261008/mainline_acceptance_600 \
  --skip-beam-search --skip-visualize --diagnostics
```

未使用旧预测缓存；600帧都实际执行新A/B/C，通过C的510帧执行D。与之前分支600帧结果逐帧核对：关键点坐标和所有16候选cost最大差异均为0。输出600张诊断图及600份诊断JSON，无绘图错误。全流程约408秒，含解码、分割、D和诊断输出，约0.68秒/帧（1.47fps）；C平均0.115秒/帧。另两组历史固定观测跨平台回放在1e-4容差内一致。

| 阶段 | 拒绝理由 | 帧数 |
|---|---|---:|
| C | cost过高 | 32 |
| C | 低cost竞争解释 | 58 |
| D后检查 | 有效中心颜色不足 | 150 |
| D后检查 | 中心颜色布局不合法 | 15 |
| D后检查 | 角点像素RMS过高 | 10 |
| 最终 | 保存供下游使用 | **335** |

510个姿态可靠帧中又拒绝175帧；这不代表这些帧的几何姿态都错误，颜色/遮挡/层可靠性检查限制了可用状态。前101帧最终保存79帧，提示后续检查存在误拒风险。335也不是经人工认证的正确帧数。

| 用户标记问题帧 | 实际结果 |
|---|---|
| 251、302、341 | C的cost门控拒绝 |
| 252、306、332、420 | C的混淆门控拒绝 |
| 403、417、424 | D后有效中心颜色不足，拒绝 |
| **305** | **仍通过；形变问题尚未被当前检查识别** |

11个已标记问题帧排除10个。没有为305追加专用阈值；也没有以这11帧的排除率宣称一般准确率。

## 输出位置

本次验收根目录：`../top16_test_runs/IMG_1912_3-14s_20261008/mainline_acceptance_600/`。

- `diagnostics/f<id>_diag.jpg`：所有600帧的原图、关键点、Top1重建、掩码和可用颜色展开图；头部说明通过/拒绝原因、cost、C和分组数。
- `diagnostics/f<id>_diag.json`：逐阶段事件、数据总线、完整Top16和可靠性分组。
- `index.html`：可按结果或11个已标记问题帧筛选的600帧诊断图库。
- `diagnostic_600_15fps.mp4`：40秒诊断回放，播放速度15fps，与计算速度不同。
- `f<id>_data.pkl`及`frame_index.txt`：335个通过帧，含源帧映射、姿态、颜色和可靠性记录。
- `pose_results.jsonl`：全部600帧的实际前端点与Top16。
- `frame_index.json`、`frame_timings.jsonl`、`timing_summary.json`、`acceptance_audit.json`：源时间映射、耗时、拒绝统计与核对结果。
- `camera.json`、`color_stage.log`、`log/`：本次K和运行日志。

本次不执行束搜索，不生成搜索表或解法路径。诊断显示Top1，同时保存完整Top16供后续审阅。

## 正式合并历史（2026-10-10）

在补齐origin历史后，确认共同祖先为1d6ca27；同事分支74c28d0和已验收current版本516510c正常分叉。
随后将远程Top16分支正式合入development/current，保留两个父提交。
备份分支backup/current-top16-integrated-20261010固定指向合并前已验收的516510c。

9处同名新增文件冲突分别位于README、adapter、frontend、d4_adapter、baseline、common、
pose_runtime、verify及worker；逐项确认差异是已验收的资源配置、诊断与平台适配，保留当前实现。
远程旧冻结路径的11个模型/库/动态库资源文件不重新引入生产源码树，实际部署资源继续统一存放
在models/video_top16；合并新增的局部.gitignore保留缓存规则并去掉模型跟踪例外。
本次正式合并不改变A/B/C/D算法、阈值或已验收的运行时代码；600帧验收结果仍适用。

## 检测模块归位与入口清理（2026-10-10）

新A公开入口为`core.module_a_detection.KeypointDetector`；定位、裁剪、关键点解码和坐标恢复移至
`core/module_a_detection/runtime/`。共享工作进程和资源路径配置移至`core/shared/`。
冻结姿态算法仍在隔离工作进程运行，extension前端仅保留加载桥接，避免同名core冲突。

旧YOLO检测器归档到`test/module_a_detection/history/`，旧集成视频脚本归档到
`test/pipeline/history/pre_top16/`，旧姿态精化图脚本归档到`test/module_c_pose/history/pre_top16/`。
Module A/B集成诊断改用新A；其他历史实验显式导入归档YOLO检测器。
run.py删除旧批处理/单帧私有入口以及不生效的--kp-model、--batch-size选项。
生产B和D的实现与默认配置不变，姿态解算与可靠性算法不变。

验证：43项主管线回归与2项adapter契约检查通过；两份固定姿态回放在1e-4容差内一致。
使用相同视频、内参、源帧180–187实际运行8帧，关键点、全部Top16、可靠性判定及6个通过帧的
颜色/姿态输出与600帧验收对应记录完全一致。8张诊断图位于
`../top16_test_runs/IMG_1912_3-14s_20261008/core_detection_refactor_smoke/diagnostics/`。
该目录的refactor_comparison.json保存对比结果；本次未重新运行600帧。
