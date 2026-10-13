# 云端运行交接：Top16 + CNN D + 束搜索

使用 `development/current` 分支。此交接只整理当前本地管线；本地没有对 yyf7.5 运行识别或束搜索，也没有调整搜索策略。所有新用例核验、环境测试、算法修改和优化回退都在云端执行。

## GitHub 之外必需的文件

保持相对仓库根目录的路径：

| 路径 | 用途 |
|---|---|
| `models/video_top16/weights/locator/detector.{xml,bin}` | A 的定位器 |
| `models/video_top16/weights/keypoints/neck_mild_fp32.{xml,bin}` | A 的关键点模型 |
| `models/video_top16/library/{core.npy,xy.npy,mask.npy,manifest.json}` | C 的候选库 |
| `models/video_top16/adjuster/best.pt` | C 的候选修正模型 |
| `models/segmentation/seg_best_edition3.pt` | B 的分割模型 |
| `models/color/small_color_cnn.onnx` | D 的已验证小型 CNN |
| `models/bfs_tables/bfs_{states,parents,depth}.npy`、`bfs_index.pkl` | 束搜索 C6 表 |
| `models/bfs_tables/bfs_c3_{states,parents,depth}.npy` | 束搜索 C3 表 |
| `test_Vedio/yyf7.5.MOV` | 本次视频 |
| `test_Vedio/yyf7.5复盘.jpg` | 人工打乱和实际复原序列的原始依据 |

`models/video_top16/asset_manifest.json` 可一并传输以核对资产；其中 native 二进制校验属于本地构建，云端重编译后会改变。C3 index.pkl 不被当前搜索入口加载，无需传输。旧 keydetection.pt、旧分割权重、训练数据、MLP 权重、sd2_inpainting、历史 output 缓存均非此配置必需。

## 本机 native 二进制不能直接用于 Linux

C 还需要 `models/video_top16/native/cube_polish.so`。源码和构建脚本已在 Git 中，云端用 GCC/Clang 编译，无需上传本机 macOS 二进制：

```bash
python extensions/video_top16/frozen/handoff_20260910/rubiks-cube-perception/test/positionSolve/native/build_cube_polish.py \
  --cc /usr/bin/gcc --output models/video_top16/native/cube_polish.so
```

## 云端环境

建议创建两个 Python 环境：主管线安装根目录 `requirements.txt`；姿态 worker 安装 `extensions/video_top16/requirements.txt`，通过 `--pose-python /path/to/pose-env/bin/python` 指定。两套 requirements 的 OpenCV 版本约束不同，不应直接在同一环境依次安装。云端需检查其 Python/CPU 架构是否有对应 OpenVINO、Torch、Numba wheel，不能把本地 `.venv-video` 复制过去。

Linux 上分割选择 `--device cpu` 或可用的 `--device cuda`，不要沿用 macOS 默认 `mps`。Top16 使用 OpenVINO；CNN D 使用 CPU ONNX Runtime。

## 本次用例还必须确定的配置

1. 相机矩阵 `camera.json`：必须对应 yyf7.5 解码后的分辨率、旋转和裁切。先在云端检查 MOV 元数据；不能把此前 IMG_1912/IMG_2215 的 K 或默认14mm直接当作本视频的真实标定。
2. 从复盘图片准确转录打乱和复原队列，并在云端核验记号、初始朝向及复原结果。打乱提供给搜索，人工复原序列只用于评估，不可注入候选或用其逆向生成所谓识别结果。
3. 确定 `--s0-frame`（视频起始打乱状态、第一次转动前的可靠帧）；不要沿用入口历史默认121。

完整入口示意（将占位符替换为云端核验值）：

```bash
python run.py test_Vedio/yyf7.5.MOV \
  --color-mode cnn --device cpu \
  --pose-python /path/to/pose-env/bin/python \
  --camera-json /path/to/yyf_camera.json \
  --scramble "人工确认打乱" --s0-frame 初始状态帧号 \
  --output-dir output/yyf_baseline --diagnostics --no-review
```

不传 `--color-mode cnn` 会继续运行 legacy D。预处理、束搜索和可视化默认串联；可先在云端使用 `--skip-beam-search --skip-visualize` 生成基线观测，再复用 PKL 调整搜索。建议保存完整帧诊断、失败帧理由、参数、代码提交号、候选路径和运行时间。

每次策略实验从已知基线分支开始；有可复现改进则独立提交，无改进则撤销本轮算法改动。验收应同时记录最终状态、与人工队列的匹配（声明整方旋转/同面合并等规范化规则）、遗漏/多余动作和耗时；仅找到另一条能复原的公式不等于恢复视频中的真实动作。
