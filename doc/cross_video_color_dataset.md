# 跨视频贴纸颜色模型实验

数据源固定为 `test_Vedio/IMG_1912.MOV` 与 `test_Vedio/finaltest.MOV`。
输出位于忽略目录 `output/cross_video_color_dataset_20261012/`，七个类别文件夹为
`white/yellow/green/blue/red/orange/uncertain`，目标每类500张真实裁剪。

## 采样与保存

`build_color_dataset.py` 从当前A/B/C或完整几何缓存取得pose，以facelet投影外接矩形裁剪，
RGB只应用cube segmentation mask，不做透视变换；目标facelet与seg交集另存mask。
`raw_crops/`保留无mask裁剪，`frames/`保留原帧上下文，`candidates.jsonl`保存视频SHA、
时间戳、投影、帧号、facelet和裁剪SHA。完整缓存复用核对解码像素与时间戳。
新随机seek的帧号按现有VideoReader的PTS/FPS规则估计，时间戳作为精确回看锚点。

finaltest的数据集专用worker使用忽略目录中已有2–20近距实验库；这不是生产默认配置变更。
IMG_1912使用历史1280px内参，finaltest使用14mm长边估计；两者均不是测量标定。

```sh
python scripts/build_color_dataset.py --source cached-img --stride 2
python scripts/build_color_dataset.py --source finaltest --stride 4
python scripts/build_color_dataset.py --source IMG_1912 --stride 12
```

## 多模态标注

`review_color_dataset.py page`生成逐格编号、隐藏类别建议的检查图。自动颜色特征只安排
候选抽样；逐图标签由助手多模态视觉检查输入，并记录检查页/格号。六色编码0–5，
uncertain沿用7；模型内部的第七logit索引6仅属于类别列表，不修改主管线UNKNOWN接口。

```sh
python scripts/review_color_dataset.py --output output/cross_video_color_dataset_20261012 page --count 150
python scripts/review_color_dataset.py --output output/cross_video_color_dataset_20261012 apply --page PAGE --codes VISUALLY_REVIEWED_CODES
```

输入代码：w白、y黄、g绿、b蓝、r红、o橙、u不确定。每格必须实际检查。
不按魔方理想布局猜颜色；严重遮挡、模糊、混合或投影无法确认记uncertain。
可判断的阴影/反光贴纸仍标实际颜色。少于25个原图目标有效像素的空白或微小裁剪
可以保留审查标签，但不计入最终500/类，以免uncertain主要由全黑重复输入构成。
标注修订采用visual_labels.jsonl同ID的最新记录，并保留先前记录。

## 最终审计与训练

```sh
python scripts/finalize_color_dataset.py --dataset output/cross_video_color_dataset_20261012
python scripts/train_color_patch_model.py --dataset output/cross_video_color_dataset_20261012 --output output/cross_video_color_model_20261012 --epochs 40
python scripts/report_color_patch_model.py --dataset output/cross_video_color_dataset_20261012 --output output/cross_video_color_model_20261012
```

审计强制每类500、3500个独立PNG SHA，并清理七个类别文件夹中的冗余审图；冗余原图与
标签日志仍保留。dataset.json固定训练材料，dataset_audit.json记录数量与来源。
近邻帧内容仍可能相似，因此不按贴纸随机拆分报告效果。

SmallColorNet：RGB+目标mask四通道、64×64、深度可分离卷积、7527个参数、七类输出。
分别运行IMG→finaltest、finaltest→IMG的按视频留出实验；只从训练视频连续1秒时间块
选择验证，并在训练边界保留0.12秒间隔。仅按验证macro recall选checkpoint，不使用
测试视频调参。报告含七类混淆矩阵、每类recall、红橙混淆、已输出颜色准确率与覆盖率。
报告脚本重新核对3500个文件指纹、RGB/mask尺寸、标签来源、训练/验证/测试的来源隔离，
由逐样本预测重算混淆矩阵，并核对checkpoint是否由验证结果选择。
`errors.jpg`展示最多100个高置信度错误，`errors.json`保留全部错误及来源ID。

这两段视频不足以证明跨相机/跨魔方通用性；助手视觉标签仍需要用户抽查，最终结果
必须如实注明标签来源。500/类尚未完成时训练脚本拒绝正式训练，不给出提前的准确率结论。

## 用户确认标签后的80/20模型比较

2026-10-13用户检查并确认视觉标签基本正确，随后采用同一固定开发划分比较四种模型。
按视频+原帧号分组，2795张训练、705张验证；仅根据类别数量平衡划分，不根据成绩挑验证集。
两视频均参与训练与验证，相邻帧仍可能相似，因此不能替代以上整视频留出的实验。

```sh
python scripts/train_color_model_comparison.py --dataset output/cross_video_color_dataset_20261012 --output output/color_model_comparison_20261013 --epochs 100
python scripts/report_color_model_comparison.py --dataset output/cross_video_color_dataset_20261012 --output output/color_model_comparison_20261013
python test/module_d_state/pooling/test_color_model_comparison.py
```

比较原7527参数CNN、345维像素统计MLP、统计与CNN混合模型、目标mask汇聚CNN。
每张图的颜色分位数、均值、方差、直方图和mask形状均来自实际输入；归一化仅拟合训练集。
模型不读取视频来源、帧号、facelet编号或姿态。全部训练100轮，以验证正确六色数量选权重。
`--device {auto,cpu,mps}`可选择CPU或Apple GPU；此次前两种在CPU、后两种在MPS完成。

按用户最终指定口径，真实或预测uncertain均不算颜色错误：95%目标以真实六色且预测六色
为分母；覆盖率另报。四种模型均超过该目标，最佳MLP为596/597=99.83%，六色覆盖率
597/608=98.19%；最小CNN为589/590=99.83%，覆盖率590/608=97.04%。
保存权重含模型名称、classes、特征均值/标准差、特征维数和参数量；加载使用同文件MODELS。
模型七类内部索引的uncertain是6，下游颜色编码仍应转换为7。
完整报告及逐个权重加载核对见`output/color_model_comparison_20261013/report.md`。
