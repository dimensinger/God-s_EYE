# 视频级颜色池化

实现按 C1–C7 顺序提交；旧模式默认保持不变，视频模式需显式启用。

## C1：公共采样

`sample_observation(obs, K)` 提供主色 Lab、原始均值、主色像素、
投影四边形、视角余弦、有效性和主色占比。无颜色统计参数时不依赖旧分类模型。
旧 D 传入原马氏参数，继续使用既有分类与过滤。

测试：`python -m unittest discover -s test/module_d_state/pooling -v`。

## C2：几何缓存

内部 `process_video(..., geometry_only=True)` 只运行 A/B/C，保存到运行目录的
`geometry/`。`GeometryCache` 核对完整状态、视频 SHA256、相机 K，并在重读时核对
帧序号、时间戳、像素摘要。缓存包含全部成功解码帧（包括几何拒绝帧）；解码失败
仍写入运行诊断，不伪造图像缓存。掩码采用压缩 NPZ，几何字段采用 JSON。
