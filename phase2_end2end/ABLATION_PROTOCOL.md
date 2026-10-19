# 混帧、架构与输入实验

使用原225张照片和同一版本教师标签，不覆盖首轮实验。

## 预先固定的实验矩阵

`output/phase2_ablation_20261019/experiment_plan.json`在任何新测试成绩产生前写入：

- 划分：mixed与temporal。
- 架构：原CNN、轻量Residual CNN、54固定格子查询的交叉注意力网络。
- 主比较：整图192，初始化种子42/123，合计12次训练。
- 输入消融：原CNN，整图384和定位裁剪192，各两种划分，种子42，4次训练。
- 所有训练60轮，AdamW，学习率0.001，weight decay0.01，余弦调度，相同颜色/接受度损失和曝光增强。只按验证集非中心格一致率选checkpoint，只按验证集二值F1选接受度阈值。

1280分割输入修正计划另外写入`input_correction_plan.json`：首批裁剪显式使用640，而edition3模型默认1280，68/225张定位失败。为不把定位漏检混入裁剪结论，保留640结果，同时用1280重建输入并补两个CNN裁剪实验。这个修正由输入审计决定，不按修正后的测试结果决定。

## 划分含义

mixed：各视频内部随机约70%/15%/15%分为训练/验证/测试，再合并三个视频。划分种子统一42，两种初始化使用相同划分；精确重复图像不能跨集合，但邻近帧可以，因此是同视频新帧插值，不是陌生视频泛化。

temporal：每个视频按合格帧时间分位点70%/85%分为前段训练、中段验证、尾段测试；两条边界两侧各剔除0.5秒。不同集合相隔至少1秒。三个集合都含三个视频，但测试尾段可能更接近复原态，存在状态分布变化；不能把mixed与temporal之差全部解释成近邻泄漏。

首轮leave-one-video报告仍保留。三个问题分别是：同一视频内是否能识别新帧、同场景之后的状态是否能识别、完全新视频是否能泛化。不存在一个划分能同时回答全部问题。

## 架构

- 原CNN：约208万参数，保留6×6空间格，固定全连接输出54×7。
- Residual CNN：轻量残差块＋空间头；借鉴[残差学习](https://arxiv.org/abs/1512.03385)，不是标准ResNet18，也不加载预训练权重。
- Query网络：卷积编码器→12×12特征→54个有固定格子身份的可学习query→两层Transformer decoder→共享颜色/接受度头。借鉴[DETR的query与图像特征交叉注意力](https://arxiv.org/abs/2005.12872)，不使用DETR集合匹配损失；这里54个槽位的身份固定。

这只是三种具体实现的统一预算比较，不足以判断整个残差或Transformer架构家族的上限。

## 输入与额外对照

重读原始视频的同一源帧，校验视频SHA及PTS。先逐像素确认192图与上一轮完全一致，再生成整图384、定位框加15%留白后缩到192的图像。标签完全不变。定位裁剪使用edition3分割器bbox，不使用姿态或标签；无框时回退完整图像并逐样本记录。crop模型需要额外定位或用户准备裁剪，不能当纯整图端到端成果。

用训练样本构造三种先验：全局每格多数颜色、同视频时间最近的帧、24×24 RGB均方距离最近的帧。复制的UNKNOWN不能冒充正确颜色，按错误计入教师已知格分母。另报告同一checkpoint输入黑图和打乱输入后的成绩，作为是否利用图像的诊断；黑图是分布外输入，不用于选权重。

训练/验证/测试均报告与教师的一致率，不声称独立人工真值准确率。重点看非中心格，同时检查覆盖率、未知误接受率和整张已知区域全对率。测试照片总数少，相邻格和相邻帧相关，两个初始化种子不是两个独立数据划分。

## 复现

```sh
# 原矩阵的640定位诊断输入；复现该实验须显式640。
/opt/anaconda3/envs/cube_visualization/bin/python -m phase2_end2end.prepare_ablation_inputs \
 --dataset output/phase2_dataset_20261019 --output output/phase2_ablation_inputs_20261019 --seg-imgsz 640

.venv-video/bin/python -m phase2_end2end.run_ablation \
 --dataset output/phase2_dataset_20261019 --inputs output/phase2_ablation_inputs_20261019 \
 --output output/phase2_ablation_20261019 --device mps

# 与当前教师一致的1280输入；使用新的目录，不覆盖上组。
/opt/anaconda3/envs/cube_visualization/bin/python -m phase2_end2end.prepare_ablation_inputs \
 --dataset output/phase2_dataset_20261019 --output output/phase2_ablation_inputs1280_20261019 --seg-imgsz 1280

.venv-video/bin/python -m phase2_end2end.ablation \
 --dataset output/phase2_dataset_20261019 --inputs output/phase2_ablation_inputs1280_20261019 \
 --output output/phase2_ablation_20261019/mixed_cnn_crop1280_42 \
 --arch cnn --input crop192 --split mixed --seed 42 --device mps
# 时间划分：将split改为temporal，output改为temporal_cnn_crop1280_42。

.venv-video/bin/python -m unittest phase2_end2end.test_contract phase2_end2end.test_ablation
```

GPU在沙箱不可见时可使用CPU；训练参数不变。所有实验目录必须新建，避免静默覆盖结果。

`infer.py`支持新checkpoint中的架构名与输入大小。crop checkpoint必须显式`--prepared-crop`，由调用者提供与训练约定一致的定位裁剪；没有定位的完整照片应使用full192/full384模型。
