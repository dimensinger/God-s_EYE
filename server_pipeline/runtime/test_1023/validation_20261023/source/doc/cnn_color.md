# Module D：小型 RGB+mask CNN

`--color-mode cnn` 启用新的 D；默认仍为 `legacy`，也保留 `video-pool`。A/B/C、相机参数、帧级质量检查与下游位板接口不变。

## 模型与输入

已验证的 `baseline` 检查点有 7,527 参数。使用同一批 2,795 / 705 的按来源帧分组训练/验证划分，没有重训。验证六色条件准确率 589/590 = 99.83%，覆盖率 590/608 = 97.04%；MLP 分别为 596/597 = 99.83%、597/608 = 98.19%。真实标签或预测为 uncertain 的样本不计入条件准确率，因此必须同时报告覆盖率。

输入为每块贴纸投影的外接矩形：RGB 先与分割 mask 相交，第四通道是 facelet ∩ segmentation 的二值 mask。裁剪最长边先限制为 128px，再等比例缩放并补零为 64×64，严格复用训练预处理；不提取 Lab、HSV、直方图或 k-means 主色。

D 使用 CPU ONNX Runtime（4 线程）一次批量处理一帧色块；不加载训练脚本或 PyTorch。权重类别顺序、预处理版本写入 ONNX 并在加载时检查；运行摘要保存权重路径与 SHA256。

## 几何与输出

- 可见面元视角余弦 >0.05；无角点约束的层先排除。
- 投影裁剪至少 8×8px，mask 交集至少 25px，交集占投影面积至少 15%，占 cube bbox 面积至少 1%。保留中心像素在 mask 内和腐蚀后最少像素门控。
- 为保持训练输入一致，网络 mask 不腐蚀；腐蚀只用于上述支持检查。
- 网络第 7 类（索引 6）转为总线 UNKNOWN=7；六色仍为 0–5。同色超 9 块时保留网络概率最高的 9 块，其余弃权，不强行改成次选色。
- 中心色须支持唯一合法旋转；冲突不靠布局强行修色，现有帧质量检查会拒绝。
- 54 贴纸顺序、sigma 面映射、theta/位板格式沿用当前 D。面内 sigma 和 theta 的历史问题不属于本次修改。
- 不再应用旧马氏椭球、红橙翻转或白色色度规则；CNN 概率写入 `facelet_confidences`。Lab、马氏距离、r90 诊断字段为 `None`，不伪造数值。采样像素诊断记录外接矩形内分割保留的实际 RGB 像素。

## 使用

从仓库根目录、`cube_visualization` 环境运行：

```bash
python run.py /path/to/video.MOV \
  --color-mode cnn --camera-json /path/to/camera.json \
  --max-frames 12 --diagnostics \
  --skip-beam-search --skip-visualize --no-review \
  --output-dir output/my_cnn_smoke
```

默认权重为 `models/color/small_color_cnn.onnx`，可用 `--color-model /path/to/model.onnx` 覆盖。权重缺失或不匹配会明确报错，不静默回退。`--max-frames` 为尝试处理帧数，非成功输出数。

复用几何缓存时，传 `--reuse-geometry <目录>`，同时沿用原缓存的相机矩阵、`--start-seconds` 和 `--max-frames`。不会重新运行 A/B/C，也不会做视频色板标定。

本地已导出权重。重新导出需要训练环境的 torch 和 onnx（部署仅需 onnxruntime）：

```bash
python scripts/export_color_cnn.py \
  output/color_model_comparison_20261013/baseline/best.pt \
  models/color/small_color_cnn.onnx
```

权重和大规模素材保留在忽略目录，不纳入 Git。

## 复现速度与验证

```bash
python scripts/benchmark_cnn_color.py \
  --dataset output/cross_video_color_dataset_20261012 \
  --model-run output/color_model_comparison_20261013 \
  --output output/cnn_vs_mlp_speed_20261013 --repeats 5

python scripts/report_cnn_benchmark.py \
  --dataset output/cross_video_color_dataset_20261012 \
  --model-run output/color_model_comparison_20261013 \
  --model models/color/small_color_cnn.onnx \
  --output output/cnn_vs_mlp_speed_20261013

python -m unittest discover -s test/module_d_state/pooling -p 'test_*.py'
python -m unittest discover -s test/pipeline/structure -p 'test_sequential_preprocess.py'
```

测速使用相同的 112 来源帧及 2,883 个候选，逐帧批量、预热 8 帧、重复 5 轮。包含输入预处理与推理，排除读盘、视频解码、模型加载、投影裁剪、A/B/C。不能把色块阶段的倍数当成整个视频管线的加速倍数。完整运行结果见 `output/cnn_vs_mlp_speed_20261013/report.md`。

这是来自两个已知视频的开发验证集，不能据此保证新相机或新魔方上的泛化。
