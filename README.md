# Rubik’s Cube Perception

完整本地 App（前端、三个接口服务、Windows 运行资源及安装启动脚本）见 [app/README.md](app/README.md)。生产算法仍位于下述原目录。

当前生产分支为 `development/current`。统一入口是 `run.py`，逐帧运行 A→B→C→D，再按需运行束搜索和视频可视化。

| 模块 | 生产实现 | 输出 |
|---|---|---|
| A 检测 | `core/module_a_detection/KeypointDetector`；D50 定位＋neck-mild 关键点 | 定位框、中心点、角点 |
| B 分割 | `core/module_b_segmentation/segmenter_hand.py`；原 YOLO-seg | 可见表面掩码 |
| C 姿态 | `core/module_c_pose/top16_solver.py` | Top16、姿态参数、cost 与混淆指数 |
| D 颜色 | `core/module_d_state/bitboard_synthesizer.py`；原 Lab 采样、聚类/Hungarian、红橙复核 | 54 面片颜色、bitboard |

A 的预处理、定位推理和关键点解码均位于 `core/module_a_detection/runtime/`。A/C 共用 `core/shared/inference_backend.py` 的常驻工作进程；冻结姿态包使用独立进程隔离同名 `core` 包。`extensions/video_top16/frontend.py` 仅是加载桥接，不再包含另一份检测实现。

## 运行

主管线 Python 使用 `cube_visualization` 环境；A/C 工作进程默认使用仓库 `.venv-video/bin/python`，也可通过 `--pose-python` 指定。资源部署见 [协作者指南](ONBOARDING.md)。

```bash
conda activate cube_visualization
python run.py /path/to/video.MOV --camera-json /path/to/camera.json \
  --start-seconds 3 --max-frames 600 --output-dir /path/to/new_output \
  --skip-beam-search --skip-visualize --diagnostics
```

`camera.json` 的 `K` 是显示方向原图的 3×3 相机矩阵，畸变系数须为零（输入已校正）。应明确提供与测试视频匹配的内参。

输出包括 `diagnostics/f*_diag.jpg` 与 JSON、`pose_results.jsonl`、帧耗时及统计；只有通过姿态与后续颜色质量检查的帧写入 `f*_data.pkl` 和 `frame_index.txt`。使用新的输出目录；完整选项见 `python run.py --help`。

## 入口与归档

生产 A 的 Python 入口为：

```python
from core.module_a_detection import KeypointDetector
```

旧的三类 YOLO `keydetection.pt` 检测器已移至 `test/module_a_detection/history/detector_yolo.py`，只供历史实验显式导入。主管线删除 `--kp-model`、`--batch-size` 及旧批处理函数；传入这些旧参数会明确报错。

`core/` 按 `pipeline`、A/B/C/D、`temporal` 和 `shared` 分组。`test/` 保存回归、集成诊断及历史实验；模型文件在 `models/` 下，不提交到 Git。

固定 A→B→C→D 顺序、54 面片编号及颜色 UNKNOWN=7 保持不变。可靠帧判定规则和 600 帧验收见 [姿态更新说明](doc/top16_mainline_update.md)。

## 回归检查

```bash
python -m unittest discover -s test/pipeline/structure -v
python -m extensions.video_top16.verify
```
