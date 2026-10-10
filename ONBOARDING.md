# 协作者上手指南

当前生产分支是 `development/current`，旧 `main` 和 `color-aware-solver` 的模型与姿态说明不再代表当前入口。

```bash
git clone https://github.com/dimensinger/God-s_EYE.git rubiks-cube-perception
cd rubiks-cube-perception
git checkout development/current
```

## 环境与资源

主管线使用 conda `cube_visualization` 环境。安装 `requirements.txt`；视频解析还需 PyAV（`av`）与显示色彩处理依赖。A/C 使用仓库 `.venv-video` 隔离环境，需要 OpenVINO、PyTorch 及冻结姿态算法依赖；可显式传入 `--pose-python` 使用已配置的解释器。隔离环境依赖列表为 [`extensions/video_top16/requirements.txt`](extensions/video_top16/requirements.txt)。勿直接用旧 YOLO 环境替代。

模型、模板和原生库均不随 Git 分发，由仓库维护者提供资源包。

| 资源 | 路径 |
|---|---|
| D50 定位模型 | `models/video_top16/weights/locator/detector.xml` 和 `.bin` |
| neck-mild 关键点模型 | `models/video_top16/weights/keypoints/neck_mild_fp32.xml` 和 `.bin` |
| 姿态候选库 | `models/video_top16/library/` |
| 姿态修正模型 | `models/video_top16/adjuster/best.pt` |
| 原生微调库 | `models/video_top16/native/cube_polish.so`（Windows 为 `.dll`） |
| 原分割模型 | `models/segmentation/seg_best_edition3.pt` |
| Module D 参数 | `test/module_d_state/development/color_analysis/mahal_params.json`（已跟踪） |

可通过 `GODSEYE_TOP16_ASSETS` 指定完整资源目录。分割模型仍通过 `--seg-model` 配置。旧 `keydetection.pt` 不参与主管线检测。

## 自检与试跑

```bash
conda activate cube_visualization
python run.py --help
python -m unittest discover -s test/pipeline/structure -v
python -m extensions.video_top16.verify
python run.py /path/to/video.MOV --camera-json /path/to/camera.json \
  --start-seconds 3 --max-frames 8 --output-dir /path/to/new_output \
  --skip-beam-search --skip-visualize --diagnostics
```

试跑前准备与视频显示方向、分辨率对应的相机矩阵。输出目录必须是新的；查看每帧诊断图及 `timing_summary.json`。工作进程启动或模型缺失的错误会保存在失败诊断中。

`run.py` 是统一主管线入口；Python 模块 A 从 `core.module_a_detection.KeypointDetector` 导入。旧 YOLO 检测器只在 `test/module_a_detection/history/`。开发实验可能故意使用归档模型，不应当作生产验收入口。

生产代码结构及可靠性规则见 [README](README.md)、[core 边界说明](core/README.md) 和 [Top16 更新说明](doc/top16_mainline_update.md)。
