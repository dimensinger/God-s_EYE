# 日常练习的离线兼容解码组件

完整版可选用 FFmpeg 7.1.6 的 libavcodec 和 libavutil。两者按 LGPL 2.1 或后续版本提供，详细条款见随包的 COPYING.LGPLv2.1，亦嵌入网页的第三方声明。编译时没有修改 FFmpeg 源码。[原始源码](https://ffmpeg.org/releases/ffmpeg-7.1.6.tar.xz)的 SHA-256 由 build.sh 校验。发布含解码模块的 HTML 时应随附该源码、许可、此目录及重新链接说明。本目录内的桥接代码和替换脚本允许自由使用、修改和再分发。允许为调试所改动的库进行反向工程。

浏览器优先原生解码。原生解码不可用时，兼容版才在本机按原始时间戳顺序解码带 hvcC 参数的 8 位和 10 位 HEVC 4:2:0 录像。需要支持 VideoFrame、WebAssembly SIMD 的浏览器。宽高须为偶数，总像素不超过 4096 × 2160。兼容回放需要浏览器支持 VP8 编码，最长 10 分钟。复盘页按需生成内存中的无声预览，最长边 640 像素。关闭复盘后释放。预览不参与识别，原视频保持原样。

FFV1 支持带独立 CodecPrivate 参数的 MKV 4:2:0 视频。使用项目锁定的 mediabunny 版本读取本轨参数。该接口涉及解封装器内部实现，升版时应重新验证真实录像。两种解码器分别构建，使用相同的调用接口。

## 编译及替换

在 Linux 中安装 WASI SDK 20。进入本目录，准备源码压缩包，设好实际路径。在新的空构建目录执行以下命令。

```sh
export SDK=/opt/wasi-sdk-20.0
export ARCHIVE="$PWD/ffmpeg-7.1.6.tar.xz"
export BUILD="$PWD/build"
export DEST="$PWD/out"
bash build.sh hevc
bash build.sh ffv1
python3 replace.py ../../GodsEye-Daily.html out/hevc.wasm replacement.html
python3 replace.py replacement.html out/ffv1.wasm replacement-all.html
```

输出文件需使用新文件名。脚本只更换指定模块和该模块的长度及校验值。若要修改库本身，先解包到 `$BUILD/hevc`，自行应用补丁并按照 build.sh 中相同参数运行 configure，再执行上面的构建及替换命令。选用自己的未配置源码包时先核验其来源，并修改本地脚本中的预期散列。

从仓库重新构建完整版时可将 DEST 设为 development/assets/compiled 的绝对路径。在已有合法完整版资源和已编译识别引擎的 development 目录执行 `node tools/build.mjs full --local-engine --hevc --ffv1`。不指定兼容选项时不会打包 FFmpeg。
