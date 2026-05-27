# 协作者上手指南

本文档帮助新合作者从零开始把仓库跑通。预计耗时 15–20 分钟（不含模型下载）。

## 0. 仓库与分支

GitHub: <https://github.com/dimensinger/God-s_EYE>

仓库有两条分支:

| 分支 | 说明 | 单帧识别准确率 |
|------|------|----------------|
| `main` | v1 baseline，纯几何 PnP 求解器（`solve_pose_v1`） | 约 50–60% |
| **`color-aware-solver`** | **当前生产分支**，颜色感知 PnP（`solve_pose_color_aware`），同时承载 `Vedio_beam_search/` 时序去噪模块 | 约 70% |

> **务必切到 `color-aware-solver` 之后再跑**。`main` 是历史基线，效果显著差。

## 1. Clone 与切分支

```bash
git clone https://github.com/dimensinger/God-s_EYE.git rubiks-cube-perception
cd rubiks-cube-perception
git checkout color-aware-solver
```

## 2. Python 环境

需要 Python 3.11 + conda。

```bash
conda create -n cube_visualization python=3.11 -y
conda activate cube_visualization
pip install -r requirements.txt
```

`requirements.txt` 含: `numpy`, `opencv-python`, `mediapipe`, `ultralytics`, `scipy`。

**硬件**: 默认走 Apple MPS（macOS）。若在 CUDA 机器上跑，把 `script/*.py` 和 `test/*.py` 里 `device="mps"` 改成 `device="cuda"`。

## 3. 模型权重与视频（仓库未携带）

这些文件被 `.gitignore` 排除，由我（仓库 owner）单独发给你。下载后按下表落位：

| 文件 | 期望路径 | 大小 |
|------|----------|------|
| `keydetection.pt` | `models/keypoint_detection/keydetection.pt` | 51 MB |
| `seg_best.pt` | `models/segmentation/seg_best.pt` | 6 MB |
| `IMG_1106.MOV` | `Vedio_beam_search/Vedio_visualization/IMG_1106.MOV` | 9 MB |
| `label_color.MOV`（可选，仅做颜色标注重训才需要） | `test/label_color.MOV` | 140 MB |

建好两个空目录之后再放进去:

```bash
mkdir -p models/keypoint_detection models/segmentation Vedio_beam_search/Vedio_visualization
# ... 把对应文件拷贝到上面三处 ...
```

> `test/color_analysis/mahal_params.json` 已经在仓库里，不需要单独传。

## 4. 五分钟自检

按下面四步顺序跑，任何一步失败说明上一步的资源没就位。

### 4.1 上游单帧基准（不依赖视频）

```bash
python test/test_pipeline_benchmark.py
```

预期: 跑完 3 帧（600 / 1500 / 2400），在 `test/` 下生成 `pipeline_benchmark_frame{600,1500,2400}.jpg`。stdout 末尾应看到三组 `bitboard: state_1=... state_2=... state_3=...`。

### 4.2 模块 C（color-aware 求解器）独立验证

```bash
python test/positionSolve/test_color_aware_solver.py
```

预期: 输出 LM 收敛信息和重投影残差; 在 `test/positionSolve/` 下生成可视化图。

### 4.3 下游时序模块单帧校验

```bash
cd Vedio_beam_search
python script/init_verify.py
cd ..
```

预期: 终端打印 `校验结果: ✓ 通过 (无矛盾)` 与 `一致性: 100.0%`。在 `Vedio_beam_search/output/` 下生成 `01_virtual_net.jpg` … `04_observed_net.jpg`。

> 这一步会同时验证：模型权重 + 视频 + `sys.path` 注入 + Mahalanobis 参数全部到位。

### 4.4 完整视频可视化（约 2–3 分钟）

```bash
cd Vedio_beam_search
python script/video_visualizer.py
cd ..
```

预期: `Vedio_beam_search/output/solution_video.mp4` 生成，约 58 帧（脚本目前只处理前 58 帧，第 59 帧因 loss 异常被跳过 — 已知问题）。

## 5. 仓库结构速览

```
rubiks-cube-perception/
├── core/                       # 上游感知管线（4 模块: A 检测 → B 分割 → C 位姿 → D 颜色）
│   ├── types.py                # FrameObservation 数据总线
│   ├── pipeline.py             # PerceptionPipeline 顺序编排
│   └── modules/                # YOLODetector / YOLOCubeSegmenter / PnPGeometrySolver / BitboardSynthesizer
├── test/                       # 各模块单元 + 端到端测试
│   ├── test_pipeline_benchmark.py
│   ├── color_analysis/         # 颜色 Mahalanobis 参数（已入库）
│   └── positionSolve/          # color-aware 求解器测试
├── Vedio_beam_search/          # 下游时序去噪（子目录 subtree，保留原 3 commit 历史）
│   ├── beam_core/              # 束搜索核心
│   ├── engine/                 # bitboard move engine
│   ├── script/                 # init_verify / video_visualizer / diag_* 等入口
│   └── Vedio_visualization/    # IMG_1106.MOV 放这里（你需单独下载）
├── models/                     # 权重，gitignore 排除（你需单独下载）
├── requirements.txt
└── ONBOARDING.md               # 本文档
```

更详细的设计说明见仓库根的 `README.md` 和 `DEV_LOG.md`。

## 6. 常见问题

**Q1. `python ... ImportError: No module named 'core'` 或 `'beam_core'`**
A1. `Vedio_beam_search/` 下的脚本依赖 `sys.path` 注入，**必须在 `Vedio_beam_search/` 目录内运行**（`cd Vedio_beam_search && python script/xxx.py`）。直接从仓库根跑会 ImportError。

**Q2. `cv2.VideoCapture` 打不开 `IMG_1106.MOV`**
A2. 文件不存在或路径不对。确认 `Vedio_beam_search/Vedio_visualization/IMG_1106.MOV` 真实存在（非软链接断链）。

**Q3. `FileNotFoundError: keydetection.pt`**
A3. 模型权重没放到位。重新检查 §3 的路径表。

**Q4. macOS 上 PyTorch 报 `MPS backend not available`**
A4. 需要 PyTorch ≥ 2.0 且 macOS ≥ 12.3。退路: 把 `device="mps"` 改成 `device="cpu"`，速度慢但能跑通。

**Q5. 切回 `main` 后跑 `init_verify.py` 失败**
A5. 预期行为。`main` 上 Module C 是纯几何 `solve_pose_v1`，没有 color-aware 接口，下游的 `state_sync.py` 调用会断。日常工作请留在 `color-aware-solver`。

## 7. 你需要联系我的场景

- 重新生成 Mahalanobis 参数（需 `label_color.MOV` 全套标注流程）
- 跑 `Rubiks_RealDatalabel_Pipeline/`（数据标注）— 这部分代码不在本仓库
- 推送代码到远端 — 任何向 `main` 分支的合并请先开 PR 不要直 push
