GodsEye 颜色识别模型 A：35k同设置实验，video_balanced seed42

这是2026-10-22补训的正式纯局部A，不是早期小库A；对应同轮上下文B seed42。
color_A_seed42_best.pt 是原始 PyTorch checkpoint，逐字节未修改、未导出；使用其中 state_dict。没有优化器状态，不是完整续训快照。

输入：单个色块RGB裁剪 + 同尺寸0/255二值区域mask。模型最终输入N×4×64×64 float32（RGB三通道+mask一通道），0..1；无整块魔方RGB、无全局分支、无位置输入。不是把B的全局输入清零。
原始定义 context_models.py 同时定义A/B/C，加载时必须 ContextColorNet('A')；此权重分类头[7,64]，没有global_features参数。原始预处理文件也保留其他变体函数，A仅使用local_tensor，不用prepare_frame/global_tensor。

预处理严格使用本包local_tensor：先把区域mask外RGB清零；长边大于128时等比缩小；再等比letterbox至64×64，RGB采用INTER_AREA，mask采用INTER_NEAREST，空白填0。不要额外套ImageNet均值方差归一化。RGB不是BGR。
mask应是实际目标色块区域（几何区域与有效魔方分割相交后的区域），不能随意改成整个矩形。裁剪和mask必须同尺寸对齐。本模型不负责检测、分割或生成mask。

最小调用（在解压目录内）：
python infer.py --rgb facelet_rgb.png --mask facelet_mask.png
需要已安装torch、numpy、opencv-python；包不自动联网或安装依赖。冒烟环境版本见SMOKE_TEST.json。
Python API：from infer import load_model, predict；predict(load_model(), rgb_uint8, binary_mask_uint8)。
输出类序：white, yellow, green, blue, red, orange, uncertain。
示例返回7类softmax及argmax，没有擅加阈值或生产容量约束。尽管含uncertain输出，本轮训练/评估没有uncertain真值，不能视作已验证的拒识安全机制。

训练：35153区域、4049上下文、30视频，video_balanced，seed42，从随机初始化；30验证节点/4680更新。按单独验证集macro最高最早节点选node23（3588更新）best，而非最后节点、不是测试集挑模型。
历史261/148样本上分别261/147正确，标签由AI视觉标注并复核，非独立新盲测或人工金标。

本包只是模型交付。没有接入或替换GitHub/生产，也没有额外整视频复原验证。
SHA256SUMS覆盖所有交付文件；provenance.json记录训练身份与原B对应权重。
