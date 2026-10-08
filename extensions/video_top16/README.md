# 视频到Top-16：第一阶段CPU基线

基于GitHub `development/current` 的 `1d6ca271733c62e41e5a9fe281b4fe0ee483fa05`，整理于2026-10-08。

本目录新增可选模块，不改动现有 `core`、`FrameObservation`、A/B/C/D接口、主入口或默认配置。新算法通过 `adapter.py` 实现现有A/C接口。B分割与D颜色仍由仓库原模块提供；本目录自身只完成视频、关键点和姿态。

## 包含的版本

原视频一次读取 → 每6帧D50定位并插值 → ROI128上的AFE10px抽帧 → 复用定位框、外扩25% → neck-mild/epoch1的320×320关键点推理 → L256_R40候选选择 → M4模型修正和4步微调 → Top-16。

包含OpenVINO定位器/关键点权重、294912候选库core/xy/mask、候选修正模型、冻结求解代码与许可文件。模型为部署格式；没有打包训练视频、训练集、研究输出和整套训练恢复环境。

默认距离范围5～20魔方边长。`--minimum-distance 2`仅放宽微调，是近距离视频上的可选实验；库起点仍在5～20。没有启用失败的时序补找、Top-1缩减或颜色重排序。Top-16中是否含正确框架仍需质量检查。

## 安装与独立视频入口

```bash
git lfs install
git lfs pull
python -m venv .venv-video
# 激活后安装；PyTorch可使用官方CPU wheel源
python -m pip install -r extensions/video_top16/requirements.txt
python extensions/video_top16/run_video.py --video YOUR_VIDEO.mp4 --camera-json camera.json --output-dir outputs/top16
```

相机文件必须给出对应原视频分辨率的内参，不自动猜焦距：

```json
{"K": [[1137.213164,0,360],[0,1137.213164,640],[0,0,1]], "image_size": [720,1280], "distortion_coefficients": [0,0,0,0,0]}
```

上面仅为033视频的历史近似估计示例，不是通用标定值。非零畸变请先矫正输入视频和内参。

Windows x64/Python3.10为已验证环境。灰度转换默认调用包内FFmpeg运行库，保持原AFE抽帧结果。其他平台可显式指定 `--gray-mode opencv`，但灰度差异可能改变抽帧，尚未验证与Windows的选帧一致性。Numba/llvmlite使用requirements指定的环境依赖，不在Git中复制整套第三方Python安装目录。运行输出目录不得含已有predictions.jsonl，避免覆盖。

输出：`predictions.jsonl`保存每个选中帧的前端点、Top16、评分、AFE原因和耗时；`summary.json`保存全视频处理/冷启动时间、各阶段统计、选中编号及错误；`anchors.json`保存定位及插值来源。定位每6源帧一次，在30fps视频约5次/秒，在60fps约10次/秒；插值最多等待5/fps秒。无ROI的源帧记录在summary的invalid_roi_frames，不视为成功姿态。

## 接入仓库现有A→B→C→D

```python
from extensions.video_top16.adapter import Backend, VideoTop16Detector, VideoTop16GeometrySolver
from core.pipeline.orchestrator import PerceptionPipeline

with Backend(python_executable="path/to/video-env/python") as backend:
    detector = VideoTop16Detector(backend)
    solver = VideoTop16GeometrySolver(backend, camera_matrix=K)
    pipeline = PerceptionPipeline(detector, existing_segmenter, solver, existing_synthesizer)
    pipeline.process_frame(obs)
    all_16 = solver.last_result["prediction"]["candidates"]
```

`existing_segmenter`、`existing_synthesizer`、`obs`和K由调用方按仓库原方式构造。这段是组合示例，不会修改run.py或默认模块。

- A写入现有 `cube_bbox=(x,y,w,h)` 整数框、原图center/vertex坐标、置信度原始记录。浮点检测框和点置信度保存在backend记录中。
- C写入第一名 `rvec/tvec=(3,1)`、axis、theta1/2。完整Top16保存在solver.last_result；不向FrameObservation临时增加字段。空结果清除上一姿态。
- 几何单位一致：魔方边长3，tvec也使用单格边长单位；上层角正方向为负右手旋转，下层角为正右手旋转。颜色/物理面身份未由匿名点确定，不据此宣称颜色状态正确。
- 本实现不依赖segmentation，不做新的手部删点或cornerSubPix；refined_corners保留实际输入点。分割mask仍保留给现有D使用，不伪造mask和颜色结果。
- Detector与Solver应配对使用同一Backend。raw_labels可传本模块已产生的前端record来复用ROI结果，不能传普通YOLO张量。单帧接口有进程通信/临时无损图像传输开销，视频测速使用独立视频入口，在同一常驻进程中处理。

冻结求解代码也使用名为core的旧内部包，所以必须在独立子进程中加载。adapter本身只导入当前仓库core，绝不以修改当前接口或sys.modules替换解决冲突。Backend用于串行逐帧，须使用with或close释放进程。

## 已有测量和限制

本笔记本double视频74.67秒、4477源帧，AFE选942帧，单次读取与ROI复用处理476.19秒。033视频5.57秒、167源帧，选31帧，处理15.75秒、含导入加载预热35.16秒。数据和硬件影响速度，这些不是任意视频的速度保证。阶段p95不能相加；候选数量和无异常不等同于正确率。

033近距离实验只放宽微调到2倍，5px内解释除最多1点外全部点的帧数2/31→17/31；这不是面片正确率。第113帧仍是已知失败例，因此默认不替换原范围。

验证记录见 `VALIDATION.md`，接口检查运行 `python -m unittest extensions.video_top16.test_adapter`。原始库路径名保留在frozen中维持相对路径，生产入口不依赖D盘工作区、远端服务器或其他checkout。第三方来源见licenses/；项目自身权利和许可沿用仓库约定。
