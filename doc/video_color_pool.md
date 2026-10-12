# 视频级颜色池化

实现按 C1–C7 顺序提交；旧模式默认保持不变，视频模式需显式启用。

## C1：公共采样

`sample_observation(obs, K)` 提供主色 Lab、原始均值、主色像素、
投影四边形、视角余弦、有效性和主色占比。无颜色统计参数时不依赖旧分类模型。
旧 D 传入原马氏参数，继续使用既有分类与过滤。

测试：`python -m unittest discover -s test/module_d_state/pooling -v`。
