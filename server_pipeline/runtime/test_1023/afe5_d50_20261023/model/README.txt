D50精确定位框模型：实际当前实验OpenVINO IR，不是L192，不是颜色B或关键点模型。
须同时下载detector.xml和detector.bin，两者放在解压后predict.py同一目录。XML是网络图定义，BIN是权重；不能只用BIN。未转换、量化或重训，本交付不包含也不声称存在原训练PT/ONNX。
运行示例：python predict.py your_frame.png
依赖：OpenVINO 2026.4.1（实测版本2026.4.1-22982-e213a147257-releases/2026/4），numpy1.26.4、opencv4.11.0、psutil。加载源码原样复制实际runtime，权重SHA与最新1450anchor50实验已存receipt及当前文件重新校验一致。
当前实际调用：OVRunner(size=320,rect=True,threads=4,precision='F')，OpenVINO CPU LATENCY，NUM_STREAMS1，f32 inference hint。
输入是已完成视频显示方向/HDR色彩处理的BGR uint8图；本示例从普通图片读取，不自行解码HLG视频。模型输入：按比例缩放最长边320，双线性，rect stride32的114灰色letterbox；BGR->RGB，NCHW float32除255。1920x1080图实际输入1x3x192x320，非硬拉伸到320正方形。
输出解码：cxcywh转xyxy，class score严格>0.45，classwise NMS IoU0.5，取class0魔方；去letterbox映回原图并clip，按score稳定降序，选择最高分框。
权重不决定每50帧采样/插值；那是上游运行策略。模型输出原始bbox也不是后续关键点ROI。最近实验后续ROI取框中心固定、1.5倍长边正方形，越界114 padding后等比320；不要误用preprocessing.py中未被此D50加载器调用的历史deployed_roi矩形函数。该源文件完整保留是为了精确提供实际decode/NMS/restore代码。
本次仅文件/哈希/源码核验，没有新模型推理或视频管线重跑。已保存历史运行验证不等于保证新环境输出逐bit相同。
