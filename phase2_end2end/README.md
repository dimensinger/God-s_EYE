# Phase II：单照片 → 规范魔方展开图

此目录隔离新实验，不替换现有主管线。分支 `PhaseII_end2end_cube_visual_inspection` 从实际的 `development/current` 建立；切分支前已有未提交的颜色数据工作保持原样。

## 问题定义与调研结论

采用教师管线生成硬伪标签，学生网络直接预测结构化状态。它属于教师学生学习，但本版本并没有将完整教师soft logits用于温度蒸馏。相关基础是 [Hinton等，2015](https://arxiv.org/abs/1503.02531)。考虑过使用[预训练ResNet18](https://docs.pytorch.org/vision/2.0/models/generated/torchvision.models.resnet18.html)迁移学习；首轮选择约两百万参数的轻量空间CNN从头训练，作为不依赖外部预训练权重的可复现基线。后续扩大数据后再比较预训练编码器与54查询的交叉注意力解码器。

人脑未显式算PnP，并不表示无须学习空间对应关系。端到端模型仍须隐式学会面身份、面内方向、遮挡和旋转。单张照片一般无法唯一决定背面状态，因此任务是**带未知格的规范展开图**；完整54格恢复需要额外多视角或时序证据，不能用配色数量约束当真实标签。

输出采用结构化54格，而非生成展开图像：更容易检查身份、统计逐格错误、对接状态估计，并避免画图损失把几何排版与识别混为一谈。展开图PNG只是确定性渲染。

## 数据契约

- 输入：整张照片BGR解码后等比例缩放、居中补黑边至192×192，模型读取RGB、CHW、float32 [0,1]。学生训练/推理均不需要bbox、分割mask、关键点或姿态。保留手和背景，因此小目标分辨率与背景相关性是已知限制。
- 输出：`color_logits [B,54,6]`；`acceptance_logits [B,54]`。后者学习教师是否接受该格，**不等于物理可见性真值**。
- 固定面序URFDLB，每面3×3按从外侧看展开图的行优先排列。中心参考色为白/红/绿/黄/橙/蓝；左右为橙/红，上下白/黄，前后绿/蓝。
- 颜色ID 0白、1黄、2绿、3蓝、4红、5橙；UNKNOWN始终为7。网络内部不引入颜色ID 6。
- body→规范坐标使用 `sigma @ BASE_POSITIONS` 最近邻的完整54格置换，面内同步旋转。标准D面行方向显式修正。与历史仅换面块的映射隔离，不更改总线或下游约定。
- 即使中心颜色由布局可推断，也不把未观测中心填入监督。转动中的层仍按其当前槽位身份记标签；层角保留在manifest用于分析。

`dataset.json`保留源视频绝对路径/哈希、源帧序号/时间戳、相机估算、教师权重及模板哈希、每格置信度、sigma、层角、PNG哈希。`audit.jsonl`包含所有抽样尝试及拒绝原因。只有`complete=true`可用于训练。失败或旧权重来源的数据不改写、不自动复用。

## 教师与质量筛选

复用当前Top16 A→B→C，再接10月17日混合数据训练的CNN D；分割固定 `seg_best_edition3.pt`，颜色模型显式指定 `output/wechat_color_model_20261017/small_color_cnn.onnx`，无旧模型回退。

视频顺序解码，按约4Hz取样；仅选中帧执行原VideoReader的HLG→SDR和显示旋转。教师图像最长边1920，相机矩阵据相同缩放后分辨率估算。IMG_1912采用已有24mm长边规则；另两段采用14mm长边假设，**均非实测相机标定，单手视频的14mm尤其是待验证假设**。

默认5–20边长距离域在finaltest试验失败，因此显式 `--near-domain` 使用已有2–20近距模板实验。`teacher_worker.py`仅在独立进程启用，保留相同代价与可靠性门限，未部署为主管线默认。该模板曾只有少量诊断验证，不能称经过完整姿态真值验收。模型和模板哈希完整落盘。

必须有真实分割、C可靠、角点RMS<25像素、唯一合法中心布局、至少两个置信度≥0.90中心及至少8格可靠颜色。无分割时拒绝，不造bbox假mask。低置信度或不可采样格设7；颜色容量弃权沿用当前D。质量门控只降低标签噪声，不能证明标签正确。

## 学生、损失与评估

四层stride-2卷积（24/48/96/128通道），6×6空间池化和384维全连接头，输出54×7。保留空间位置，避免全局平均池化丢掉格子对应关系。曝光轻增强，避免把翻转后的照片配上未变换的格子标签。AdamW，余弦学习率，40轮，固定随机种子42。

颜色损失只在教师已知格计算置信度加权交叉熵；另外以0.5权重学习教师接受度二值损失。每次完整留出一个视频，另外两个视频后20%时间段验证，切分边界两侧各留1秒隔离。仅验证集选择epoch和接受度阈值；检查输入哈希不能跨集合重复。

三个留一视频实验只代表**学生对教师的跨视频一致性**。教师颜色训练已包含这些来源，教师并非全新视频外部测试；不存在独立人工完整展开图真值，不能把一致率称为真实识别准确率。报告同时包含所有教师已知格与非中心格一致率、选择性一致率/覆盖率、未知格误接受率、整张可观测展开图全对率，以及仅依据训练集每位置多数颜色的先验基线。禁止以大量未知格或中心固定颜色掩盖困难格错误。

## 复现

从仓库根目录运行。视觉教师需要本机OpenVINO权限；沙箱中的CPU插件初始化失败是环境限制。现有`.venv-video`训练环境避免conda环境的重复OpenMP运行时冲突。

```sh
/opt/anaconda3/envs/cube_visualization/bin/python -m phase2_end2end.build_dataset \
  --videos test_Vedio/IMG_1912.MOV test_Vedio/finaltest.MOV test_Vedio/单手.MOV \
  --output output/phase2_dataset_20261019 --hz 4 --near-domain

.venv-video/bin/python -m unittest phase2_end2end.test_contract

.venv-video/bin/python -m phase2_end2end.train \
  --dataset output/phase2_dataset_20261019 \
  --heldout finaltest --output output/phase2_runs_20261019/holdout_finaltest --epochs 40
# 其余两折将heldout改为 IMG_1912 和 单手，分别使用新输出目录。

.venv-video/bin/python -m phase2_end2end.infer \
  --checkpoint output/phase2_runs_20261019/holdout_finaltest/best.pt \
  --image /path/to/photo.jpg --output output/phase2_prediction
```

输出目录必须不存在，避免覆盖已生成的数据或结果。近距教师依赖现有 `output/finaltest_settings_investigation/near_library/{core,xy,mask}.npy` 和 `near_config.json`；若缺失会明确失败。它们可由本目录 `prepare_near_assets.py` 在隔离输出目录重建，不能误用旧分割缓存代替。

近距资源重建（仅在资源缺失时需要）：

```sh
.venv-video/bin/python phase2_end2end/prepare_near_assets.py --output output/phase2_teacher_assets
# 构建数据时设置 PHASE2_NEAR_ASSETS=output/phase2_teacher_assets
```

三个留一视频实验完成后，使用三次内部验证所选轮数与阈值的中位数，在全部样本重新训练交付模型：

```sh
.venv-video/bin/python -m phase2_end2end.fit_all \
  --dataset output/phase2_dataset_20261019 --runs output/phase2_runs_20261019 \
  --output output/phase2_runs_20261019/all_videos
```

全数据模型没有独立测试集；不能把交叉验证各折的成绩直接贴到该检查点上。所有权重、图片和大型输出均留在gitignored `output/`。

完整三折及全数据重训可一次复现：

```sh
.venv-video/bin/python -m phase2_end2end.run_experiments \
  --dataset output/phase2_dataset_20261019 --output output/phase2_runs_new --epochs 40
```

首轮实测数字与限制见 [RESULTS.md](RESULTS.md)。

第二轮已完成混合视频帧、时间尾段、三种网络架构及两种输入放大对照，共18次训练。方法与复现见 [ABLATION_PROTOCOL.md](ABLATION_PROTOCOL.md)，实测结果见 [ABLATION_RESULTS.md](ABLATION_RESULTS.md)。新架构可通过同一个`infer.py`加载；裁剪模型需显式确认已准备定位裁剪。
