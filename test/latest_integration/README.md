# yyf7.5 新版管线测试

输入记录见 `yyf7_5_input.json`。打乱来自用户的 `test_Vedio/yyf7.5复盘.jpg`；图中复原步骤只用于运行后核对，不能输入视觉或束搜索。打乱接复原步骤经 min2phase 状态引擎验证为完整还原。

## 2026-10-20 本地检查

- 合入远端 `development/current` 的 `663328e78cc7df5397d0ea71d999fafbcfc4d1f2`。
- 发布完整性、色块索引对齐、容噪搜索、堆优化、颜色校验及只读回退共 54 项 unittest 通过。
- 视频 PyAV 实际解码 527 帧，原始缓冲区 1920×1080；显示方向为竖屏。文件 SHA256 保存在 JSON 中。
- **尚未重新完成完整视频推理。** 本机 macOS 被新版 Linux x86_64 平台检查拒绝；本地未找到完整新版资源，已配置服务器连接超时。远端历史验收不算本次运行结果。

## Linux 复测

按 `extensions/latest/README.md` 配置两套 Python 环境及完整资源。在仓库根目录运行（替换资源路径和解释器路径）：

```sh
python run_latest.py --assets /path/to/latest-assets --check-assets
python run_latest.py test_Vedio/yyf7.5.MOV \
  --assets /path/to/latest-assets \
  --pose-python /path/to/pose-python \
  --scramble "U L D F U' L2 U L' B' D2 R' D L2 U2 R2 L2 D B2 U D'" \
  --s0-frame 0 --focal-mm 14 --sensor-h-mm 24 \
  --output output/yyf_latest_fresh
```

14/24 是发布验收采用的相机参数，不是这段视频的实测标定。输出目录必须不存在。保留 `search_result.json`、`rank0_moves.txt`、计时、输入身份和运行日志，报告实际最终还原情况及速度。
